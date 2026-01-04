import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticCommunicationLoss(nn.Module):
    """
    Joint loss function for semantic communication system.

    Args:
        mse_weight (float): Weight for MSE loss
        codebook_weight (float): Weight for codebook loss
        perceptual_weight (float): Weight for perceptual loss (optional)
    """

    def __init__(self, mse_weight=1.0, codebook_weight=1.0, perceptual_weight=0.0):
        super().__init__()

        self.mse_weight = mse_weight
        self.codebook_weight = codebook_weight
        self.perceptual_weight = perceptual_weight

        self.mse_loss = nn.MSELoss()

    def mse_loss_fn(self, x_recon, x_target):
        """Mean Squared Error loss."""
        return self.mse_loss(x_recon, x_target)

    def perceptual_loss_fn(self, x_recon, x_target, feature_extractor=None):
        """
        Perceptual loss using feature extractor.
        If no feature extractor provided, returns 0.
        """
        if self.perceptual_weight == 0.0 or feature_extractor is None:
            return torch.tensor(0.0, device=x_recon.device)

        with torch.no_grad():
            feat_recon = feature_extractor(x_recon)
            feat_target = feature_extractor(x_target)

        return F.mse_loss(feat_recon, feat_target)

    def forward(self, x_recon, x_target, vq_loss=None, feature_extractor=None):
        """
        Compute total loss.

        Args:
            x_recon (torch.Tensor): Reconstructed image [B, 1, H, W]
            x_target (torch.Tensor): Target image [B, 1, H, W]
            vq_loss (torch.Tensor): VQ-VAE loss (codebook + commitment)
            feature_extractor (nn.Module): Optional feature extractor for perceptual loss

        Returns:
            dict: Dictionary containing individual losses and total loss
        """
        losses = {}

        # MSE loss
        mse_loss = self.mse_loss_fn(x_recon, x_target)
        losses['mse'] = mse_loss

        # Codebook loss (from VQ-VAE)
        if vq_loss is not None:
            losses['codebook'] = vq_loss
        else:
            losses['codebook'] = torch.tensor(0.0, device=x_recon.device)

        # Perceptual loss
        if self.perceptual_weight > 0:
            perceptual_loss = self.perceptual_loss_fn(x_recon, x_target, feature_extractor)
            losses['perceptual'] = perceptual_loss
        else:
            losses['perceptual'] = torch.tensor(0.0, device=x_recon.device)

        # Total loss
        losses['total'] = (
            self.mse_weight * losses['mse'] +
            self.codebook_weight * losses['codebook'] +
            self.perceptual_weight * losses['perceptual']
        )

        return losses


class PSNR(nn.Module):
    """Peak Signal-to-Noise Ratio metric."""

    def __init__(self):
        super().__init__()

    def forward(self, x_recon, x_target):
        """
        Compute PSNR.

        Args:
            x_recon: Reconstructed image
            x_target: Target image

        Returns:
            PSNR value in dB
        """
        mse = F.mse_loss(x_recon, x_target)
        if mse == 0:
            return float('inf')

        max_val = x_target.max()
        psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
        return psnr


class SSIM(nn.Module):
    """Structural Similarity Index."""

    def __init__(self, window_size=11, size_average=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(window_size, self.channel)

    def _create_window(self, window_size, channel):
        """Create Gaussian window."""
        def gaussian(window_size, sigma):
            gauss = torch.Tensor([
                torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)))
                for x in range(window_size)
            ])
            return gauss / gauss.sum()

        _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        """Compute SSIM."""
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    def forward(self, img1, img2):
        """Compute SSIM."""
        if self.window.device != img1.device:
            self.window = self.window.to(img1.device)

        return self._ssim(img1, img2, self.window, self.window_size, self.channel, self.size_average)


class CodebookUtilization(nn.Module):
    """Monitor codebook utilization."""

    def __init__(self):
        super().__init__()

    def forward(self, encodings):
        """
        Compute codebook utilization statistics.

        Args:
            encodings (torch.Tensor): One-hot encodings [N, num_embeddings]

        Returns:
            dict: Utilization statistics
        """
        # Count usage of each codebook entry
        usage_count = encodings.sum(dim=0)  # [num_embeddings]

        # Number of used codes
        num_used = (usage_count > 0).sum().item()

        # Utilization percentage
        utilization = num_used / usage_count.shape[0]

        # Entropy of usage distribution
        usage_prob = usage_count / usage_count.sum()
        entropy = -(usage_prob * torch.log(usage_prob + 1e-10)).sum()

        return {
            'num_used': num_used,
            'total_codes': usage_count.shape[0],
            'utilization': utilization,
            'entropy': entropy.item()
        }


class AdaptiveLossWeights(nn.Module):
    """
    Adaptive loss weights based on training progress.

    Args:
        initial_mse_weight (float): Initial MSE weight
        initial_codebook_weight (float): Initial codebook weight
        target_mse_weight (float): Target MSE weight
        target_codebook_weight (float): Target codebook weight
        warmup_epochs (int): Number of epochs for weight adaptation
    """

    def __init__(self, initial_mse_weight=1.0, initial_codebook_weight=0.1,
                 target_mse_weight=1.0, target_codebook_weight=1.0,
                 warmup_epochs=10):
        super().__init__()

        self.initial_mse_weight = initial_mse_weight
        self.initial_codebook_weight = initial_codebook_weight
        self.target_mse_weight = target_mse_weight
        self.target_codebook_weight = target_codebook_weight
        self.warmup_epochs = warmup_epochs

    def get_weights(self, current_epoch):
        """
        Get adaptive weights for current epoch.

        Args:
            current_epoch (int): Current training epoch

        Returns:
            dict: Current loss weights
        """
        progress = min(current_epoch / self.warmup_epochs, 1.0)

        mse_weight = self.initial_mse_weight + (self.target_mse_weight - self.initial_mse_weight) * progress
        codebook_weight = self.initial_codebook_weight + (self.target_codebook_weight - self.initial_codebook_weight) * progress

        return {
            'mse_weight': mse_weight,
            'codebook_weight': codebook_weight
        }


if __name__ == '__main__':
    # Test loss functions
    batch_size = 4
    x_recon = torch.randn(batch_size, 1, 224, 224)
    x_target = torch.randn(batch_size, 1, 224, 224)
    vq_loss = torch.tensor(0.5)

    # Test Semantic Communication Loss
    loss_fn = SemanticCommunicationLoss(mse_weight=1.0, codebook_weight=1.0)
    losses = loss_fn(x_recon, x_target, vq_loss)

    print("Loss values:")
    for key, value in losses.items():
        print(f"  {key}: {value.item():.4f}")

    # Test PSNR
    psnr_fn = PSNR()
    psnr = psnr_fn(x_recon, x_target)
    print(f"\nPSNR: {psnr.item():.2f} dB")

    # Test SSIM
    ssim_fn = SSIM()
    ssim = ssim_fn(x_recon, x_target)
    print(f"SSIM: {ssim.item():.4f}")

    # Test Codebook Utilization
    encodings = torch.randn(batch_size * 49, 256)
    encodings = F.one_hot(torch.randint(0, 256, (batch_size * 49,)), 256).float()
    util_fn = CodebookUtilization()
    utilization = util_fn(encodings)
    print(f"\nCodebook Utilization:")
    print(f"  Used codes: {utilization['num_used']}/{utilization['total_codes']}")
    print(f"  Utilization: {utilization['utilization']*100:.2f}%")
    print(f"  Entropy: {utilization['entropy']:.4f}")

    # Test Adaptive Loss Weights
    adaptive_fn = AdaptiveLossWeights()
    for epoch in [0, 5, 10, 20]:
        weights = adaptive_fn.get_weights(epoch)
        print(f"\nEpoch {epoch} weights:")
        print(f"  MSE: {weights['mse_weight']:.4f}")
        print(f"  Codebook: {weights['codebook_weight']:.4f}")
