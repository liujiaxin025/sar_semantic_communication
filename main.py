#!/usr/bin/env python3
"""
Main training script for SAR Semantic Communication System.

Usage:
    python main.py --config configs/default.yaml
    python main.py --data_dir /path/to/SSDD --batch_size 16 --epochs 100
"""

import argparse
import os
import yaml
import torch
import numpy as np

from train import train, SARSemanticCommunicationSystem
from dataset import create_dataloaders
from utils.losses import SemanticCommunicationLoss, PSNR, SSIM


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='SAR Semantic Communication System')

    # Data
    parser.add_argument('--data_dir', type=str, default='/path/to/SSDD',
                        help='Path to SSDD dataset')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')

    # Training
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Model
    parser.add_argument('--embed_dim', type=int, default=96,
                        help='Embedding dimension for Swin Transformer')
    parser.add_argument('--num_vq_embeddings', type=int, default=256,
                        help='Number of codebook vectors')
    parser.add_argument('--vq_embedding_dim', type=int, default=128,
                        help='Dimension of codebook vectors')

    # Loss
    parser.add_argument('--mse_weight', type=float, default=1.0,
                        help='Weight for MSE loss')
    parser.add_argument('--codebook_weight', type=float, default=1.0,
                        help='Weight for codebook loss')

    # Channel
    parser.add_argument('--snr_min', type=float, default=0.0,
                        help='Minimum SNR in dB')
    parser.add_argument('--snr_max', type=float, default=20.0,
                        help='Maximum SNR in dB')
    parser.add_argument('--val_snr', type=float, default=10.0,
                        help='SNR for validation')

    # System
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./runs',
                        help='Directory for tensorboard logs')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint every N epochs')

    # Config file
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')

    # Resume
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    # Test mode
    parser.add_argument('--test_only', action='store_true',
                        help='Only run test')

    return parser.parse_args()


def load_config(args):
    """Load configuration from YAML file if provided."""
    if args.config is None:
        return None

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    return config


def merge_config(args, config):
    """Merge command line args with config file."""
    if config is None:
        config = {}

    # Command line args override config file
    for key, value in vars(args).items():
        if value is not None and key != 'config':
            config[key] = value

    return config


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Main function."""
    args = parse_args()

    # Load config from file
    config = load_config(args)

    # Merge with command line args
    config = merge_config(args, config)

    # Set seeds
    set_seed(config['seed'])

    # Create directories
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)

    # Save config
    config_save_path = os.path.join(config['checkpoint_dir'], 'config.yaml')
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f)

    # Print config
    print("=" * 50)
    print("Configuration:")
    print("=" * 50)
    for key, value in sorted(config.items()):
        print(f"{key}: {value}")
    print("=" * 50)

    # Add SNR range to config
    config['snr_range'] = (config['snr_min'], config['snr_max'])

    # Train or test
    if config.get('test_only', False):
        print("\nRunning in test mode...")
        test(config)
    else:
        print("\nStarting training...")
        train(config)


def test(config):
    """Test the model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = SARSemanticCommunicationSystem(
        embed_dim=config['embed_dim'],
        num_vq_embeddings=config['num_vq_embeddings'],
        vq_embedding_dim=config['vq_embedding_dim']
    ).to(device)

    # Load checkpoint
    checkpoint_path = config.get('resume')
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config['checkpoint_dir'], 'best_model.pth')

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}")
        return

    # Create dataloader
    dataloaders = create_dataloaders(
        root_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        img_size=config['img_size']
    )

    # Test at different SNR levels
    from train import AWGNChannel, validate

    model.eval()
    criterion = SemanticCommunicationLoss(
        mse_weight=config['mse_weight'],
        codebook_weight=config['codebook_weight']
    )

    snr_levels = [0, 5, 10, 15, 20, 25]

    print("\n" + "=" * 50)
    print("Test Results")
    print("=" * 50)
    print(f"{'SNR (dB)':<10} {'Loss':<12} {'PSNR (dB)':<12} {'SSIM':<12}")
    print("-" * 50)

    for snr_db in snr_levels:
        channel = AWGNChannel(fixed_snr=snr_db)
        val_losses, val_psnr, val_ssim = validate(
            model, dataloaders['val'], criterion, device, channel, snr_db=snr_db
        )

        print(f"{snr_db:<10.1f} {val_losses['total']:<12.4f} {val_psnr:<12.2f} {val_ssim:<12.4f}")

    print("=" * 50)


if __name__ == '__main__':
    main()
