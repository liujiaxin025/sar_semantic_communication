import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from dataset import create_dataloaders
from models.swin_encoder import SwinEncoder
from models.fim import FeatureImportanceModule
from models.vq_vae import VQVAE
from models.decoder import SwinDecoder
from utils.losses import SemanticCommunicationLoss, PSNR, SSIM


class AWGNChannel:
    """AWGN (Additive White Gaussian Noise) Channel Simulator."""

    def __init__(self, snr_range=None, fixed_snr=None):
        """
        Args:
            snr_range (tuple): (min_snr, max_snr) in dB for random SNR
            fixed_snr (float): Fixed SNR in dB
        """
        self.snr_range = snr_range
        self.fixed_snr = fixed_snr

    def db2pow(self, snr_db):
        """Convert dB to power ratio."""
        return 10 ** (snr_db / 10)

    def add_noise(self, signal, snr_db=None):
        """
        Add AWGN to signal.

        Args:
            signal (torch.Tensor): Input signal [B, C, H, W] or [B, N]
            snr_db (float): SNR in dB (overrides fixed/range SNR)

        Returns:
            noisy_signal (torch.Tensor): Signal with added noise
            actual_snr (torch.Tensor): Actual SNR values used
        """
        device = signal.device
        dtype = signal.dtype
        shape = signal.shape

        # Flatten signal to [B, -1]
        signal_flat = signal.view(signal.size(0), -1)

        # Determine SNR
        if snr_db is None:
            if self.fixed_snr is not None:
                snr_db = self.fixed_snr
            elif self.snr_range is not None:
                snr_db = torch.rand(signal.size(0), device=device) * \
                         (self.snr_range[1] - self.snr_range[0]) + self.snr_range[0]
            else:
                snr_db = torch.tensor(10.0)  # Default 10 dB

        if isinstance(snr_db, torch.Tensor):
            snr_db = snr_db.to(device)

        # Compute signal power
        signal_power = torch.mean(signal_flat ** 2, dim=1, keepdim=True)  # [B, 1]

        # Compute noise power based on SNR
        snr_linear = self.db2pow(snr_db) if isinstance(snr_db, (int, float)) else \
                     10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear

        # Generate noise
        noise = torch.randn_like(signal_flat) * torch.sqrt(noise_power)

        # Add noise to signal
        noisy_flat = signal_flat + noise

        # Reshape back
        noisy_signal = noisy_flat.view(shape)

        return noisy_signal, snr_db

    def __call__(self, signal, snr_db=None):
        return self.add_noise(signal, snr_db)


class SARSemanticCommunicationSystem(nn.Module):
    """
    Complete SAR Semantic Communication System.

    Components:
    - Encoder: Swin Transformer
    - FIM: Feature Importance Module
    - VQ-VAE: Vector Quantization
    - Channel: AWGN
    - Decoder: Swin Decoder
    """

    def __init__(self, embed_dim=96, num_vq_embeddings=256, vq_embedding_dim=128):
        super().__init__()

        # Encoder
        self.encoder = SwinEncoder(embed_dim=embed_dim)

        # FIM
        in_channels = [embed_dim * (2 ** i) for i in range(4)]
        self.fim = FeatureImportanceModule(in_channels=in_channels)

        # VQ-VAE (applied to highest level features)
        self.vq_vae = VQVAE(
            in_channels=in_channels[-1],
            hidden_channels=256,
            num_embeddings=num_vq_embeddings,
            embedding_dim=vq_embedding_dim
        )

        # Decoder
        self.decoder = SwinDecoder(
            embed_dim=embed_dim,
            in_channels=in_channels[-1],
            out_channels=1
        )

    def encode(self, x, snr):
        """Encode input image with channel-aware feature importance."""
        # Extract features
        features = self.encoder(x)

        # Apply FIM
        weighted_features = self.fim(features, snr)

        return weighted_features

    def quantize(self, features):
        """Quantize features using VQ-VAE."""
        # Apply VQ-VAE to highest level features
        highest_features = features[-1]
        quantized, perplexity, vq_loss = self.vq_vae(highest_features)

        # Replace highest features with quantized version
        features[-1] = quantized

        return features, perplexity, vq_loss

    def transmit(self, features, snr_db, channel):
        """Transmit through AWGN channel."""
        noisy_features = []
        for feat in features:
            noisy_feat, _ = channel(feat, snr_db)
            noisy_features.append(noisy_feat)

        return noisy_features

    def decode(self, features):
        """Decode features to reconstruct image."""
        reconstructed = self.decoder(features)
        return reconstructed

    def forward(self, x, snr, channel):
        """
        Complete forward pass.

        Args:
            x (torch.Tensor): Input SAR image [B, 1, 224, 224]
            snr (torch.Tensor): SNR values [B]
            channel (AWGNChannel): Channel simulator

        Returns:
            reconstructed (torch.Tensor): Reconstructed image
            losses (dict): Dictionary of losses
        """
        # Encode
        features = self.encode(x, snr)

        # Quantize
        quantized_features, perplexity, vq_loss = self.quantize(features)

        # Add channel noise (using average SNR)
        avg_snr = snr.mean() if isinstance(snr, torch.Tensor) else snr
        noisy_features = self.transmit(quantized_features, avg_snr, channel)

        # Decode
        reconstructed = self.decode(noisy_features)

        return reconstructed, vq_loss, perplexity


def train_epoch(model, dataloader, criterion, optimizer, device, channel, epoch):
    """Train for one epoch."""
    model.train()
    total_losses = {key: 0.0 for key in ['total', 'mse', 'codebook']}

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, images in enumerate(pbar):
        images = images.to(device)

        # Random SNR for each batch
        snr = torch.rand(images.size(0), device=device) * 20 + 0  # SNR in [0, 20] dB

        # Forward pass
        optimizer.zero_grad()
        reconstructed, vq_loss, perplexity = model(images, snr, channel)

        # Compute losses
        losses = criterion(reconstructed, images, vq_loss)

        # Backward pass
        losses['total'].backward()
        optimizer.step()

        # Accumulate losses
        for key in total_losses.keys():
            total_losses[key] += losses[key].item()

        # Update progress bar
        pbar.set_postfix({
            'Loss': f"{losses['total'].item():.4f}",
            'MSE': f"{losses['mse'].item():.4f}",
            'PPL': f"{perplexity.item():.2f}"
        })

    # Average losses
    num_batches = len(dataloader)
    avg_losses = {key: val / num_batches for key, val in total_losses.items()}

    return avg_losses


def validate(model, dataloader, criterion, device, channel, snr_db=10):
    """Validate the model."""
    model.eval()
    total_losses = {key: 0.0 for key in ['total', 'mse', 'codebook']}

    psnr_fn = PSNR()
    ssim_fn = SSIM()
    psnr_list = []
    ssim_list = []

    with torch.no_grad():
        for images in dataloader:
            images = images.to(device)

            # Fixed SNR for validation
            snr = torch.full((images.size(0),), snr_db, device=device)

            # Forward pass
            reconstructed, vq_loss, perplexity = model(images, snr, channel)

            # Compute losses
            losses = criterion(reconstructed, images, vq_loss)

            # Compute metrics
            psnr = psnr_fn(reconstructed, images)
            ssim = ssim_fn(reconstructed, images)

            psnr_list.append(psnr.item())
            ssim_list.append(ssim.item())

            # Accumulate losses
            for key in total_losses.keys():
                total_losses[key] += losses[key].item()

    # Average losses and metrics
    num_batches = len(dataloader)
    avg_losses = {key: val / num_batches for key, val in total_losses.items()}
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)

    return avg_losses, avg_psnr, avg_ssim


def train(config):
    """Main training function."""
    # Set random seeds
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    dataloaders = create_dataloaders(
        root_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        img_size=config['img_size']
    )

    print(f"Train samples: {len(dataloaders['train'].dataset)}")
    print(f"Val samples: {len(dataloaders['val'].dataset)}")

    # Create model
    model = SARSemanticCommunicationSystem(
        embed_dim=config.get('embed_dim', 96),
        num_vq_embeddings=config.get('num_vq_embeddings', 256),
        vq_embedding_dim=config.get('vq_embedding_dim', 128)
    ).to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Loss function
    criterion = SemanticCommunicationLoss(
        mse_weight=config.get('mse_weight', 1.0),
        codebook_weight=config.get('codebook_weight', 1.0)
    )

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['lr'],
        betas=(0.9, 0.999)
    )

    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'],
        eta_min=1e-6
    )

    # Channel
    channel = AWGNChannel(
        snr_range=config.get('snr_range', (0, 20))
    )

    # Tensorboard
    writer = SummaryWriter(log_dir=config['log_dir'])

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(1, config['epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['epochs']}")

        # Train
        train_losses = train_epoch(
            model, dataloaders['train'], criterion, optimizer, device, channel, epoch
        )

        # Validate
        val_losses, val_psnr, val_ssim = validate(
            model, dataloaders['val'], criterion, device, channel,
            snr_db=config.get('val_snr', 10)
        )

        # Update learning rate
        scheduler.step()

        # Log metrics
        print(f"Train Loss: {train_losses['total']:.4f}")
        print(f"Val Loss: {val_losses['total']:.4f}")
        print(f"Val PSNR: {val_psnr:.2f} dB")
        print(f"Val SSIM: {val_ssim:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        writer.add_scalar('Loss/train', train_losses['total'], epoch)
        writer.add_scalar('Loss/val', val_losses['total'], epoch)
        writer.add_scalar('PSNR/val', val_psnr, epoch)
        writer.add_scalar('SSIM/val', val_ssim, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, os.path.join(config['checkpoint_dir'], 'best_model.pth'))
            print("Saved best model")

        # Save periodic checkpoint
        if epoch % config.get('save_freq', 10) == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_losses['total'],
            }, os.path.join(config['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth'))

    writer.close()
    print("\nTraining completed!")


if __name__ == '__main__':
    # Configuration
    config = {
        'data_dir': '/path/to/SSDD',  # Replace with actual path
        'log_dir': './runs',
        'checkpoint_dir': './checkpoints',
        'batch_size': 8,
        'num_workers': 4,
        'img_size': 224,
        'epochs': 100,
        'lr': 1e-4,
        'seed': 42,
        'embed_dim': 96,
        'num_vq_embeddings': 256,
        'vq_embedding_dim': 128,
        'mse_weight': 1.0,
        'codebook_weight': 1.0,
        'snr_range': (0, 20),
        'val_snr': 10,
        'save_freq': 10,
    }

    # Create checkpoint directory
    os.makedirs(config['checkpoint_dir'], exist_ok=True)

    # Train
    train(config)
