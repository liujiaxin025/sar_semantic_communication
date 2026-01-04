import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureImportanceModule(nn.Module):
    """
    Feature Importance Module (FIM) for semantic communication.
    Adapts feature importance based on channel SNR conditions.

    Args:
        in_channels (list): List of input channels for each feature scale
        num_features (int): Number of feature maps to process
        hidden_dim (int): Hidden dimension for SNR processing
    """

    def __init__(self, in_channels, num_features=4, hidden_dim=128):
        super().__init__()

        self.num_features = num_features
        self.in_channels = in_channels

        # SNR encoder
        self.snr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_features),
            nn.Sigmoid()  # Importance weights in [0, 1]
        )

        # Feature normalization and adaptation
        self.adapt_layers = nn.ModuleList([
            nn.Sequential(
                nn.BatchNorm2d(ch),
                nn.Conv2d(ch, ch, kernel_size=1),
                nn.ReLU()
            )
            for ch in in_channels
        ])

        # Global pooling for feature statistics
        self.global_pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(1) for _ in range(num_features)
        ])

    def forward(self, features, snr):
        """
        Forward pass.

        Args:
            features (list): List of feature maps at different scales [B, C, H, W]
            snr (torch.Tensor): SNR values [B] or [B, 1]

        Returns:
            list: Weighted feature maps
        """
        if snr.dim() == 1:
            snr = snr.unsqueeze(-1)  # [B, 1]

        # Compute importance weights from SNR
        importance_weights = self.snr_encoder(snr)  # [B, num_features]
        importance_weights = importance_weights.unsqueeze(-1).unsqueeze(-1)  # [B, num_features, 1, 1]

        # Process and weight features
        weighted_features = []
        for i, (feat, adapt_layer, pool) in enumerate(zip(features, self.adapt_layers, self.global_pools)):
            # Adapt features
            feat_adapted = adapt_layer(feat)

            # Get importance weight for this feature
            weight = importance_weights[:, i:i+1, :, :]  # [B, 1, 1, 1]

            # Apply importance weighting
            feat_weighted = feat_adapted * weight

            weighted_features.append(feat_weighted)

        return weighted_features


class ChannelAdaptiveFIM(nn.Module):
    """
    Channel-Adaptive Feature Importance Module.
    Uses attention mechanism to adaptively weight features based on both SNR and feature content.

    Args:
        in_channels (list): List of input channels for each feature scale
        num_features (int): Number of feature maps
        hidden_dim (int): Hidden dimension
    """

    def __init__(self, in_channels, num_features=4, hidden_dim=128):
        super().__init__()

        self.num_features = num_features
        self.in_channels = in_channels

        # SNR conditioning network
        self.snr_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim)
        )

        # Feature attention networks
        self.attention_nets = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(ch, ch // 4, 1),
                nn.ReLU(),
                nn.Conv2d(ch // 4, ch, 1),
                nn.Sigmoid()
            )
            for ch in in_channels
        ])

        # SNR-conditioned scaling
        self.snr_scaling = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + ch, ch),
                nn.Sigmoid()
            )
            for ch in in_channels
        ])

    def forward(self, features, snr):
        """
        Forward pass with channel-adaptive weighting.

        Args:
            features (list): List of feature maps [B, C, H, W]
            snr (torch.Tensor): SNR values [B] or [B, 1]

        Returns:
            list: Channel-adaptively weighted features
        """
        if snr.dim() == 1:
            snr = snr.unsqueeze(-1)

        B = features[0].size(0)
        device = features[0].device

        # Process SNR
        snr_feat = self.snr_mlp(snr)  # [B, hidden_dim]

        # Apply attention and SNR-based scaling
        weighted_features = []
        for i, (feat, attn_net, scale_net) in enumerate(zip(
            features, self.attention_nets, self.snr_scaling
        )):
            # Spatial attention
            attn_map = attn_net(feat)  # [B, C, 1, 1]
            feat_attended = feat * attn_map

            # Get channel-wise statistics
            feat_stats = torch.mean(feat_attended, dim=[2, 3])  # [B, C]

            # Combine with SNR features
            combined = torch.cat([snr_feat, feat_stats], dim=1)  # [B, hidden_dim + C]
            scale = scale_net(combined).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

            # Apply scaling
            feat_weighted = feat_attended * scale
            weighted_features.append(feat_weighted)

        return weighted_features


class DynamicFIM(nn.Module):
    """
    Dynamic Feature Importance Module with learnable SNR thresholds.
    Implements dynamic feature selection based on SNR regions.

    Args:
        in_channels (list): List of input channels
        num_features (int): Number of feature maps
        snr_thresholds (list): Learnable SNR thresholds for feature selection
    """

    def __init__(self, in_channels, num_features=4, snr_thresholds=None):
        super().__init__()

        self.num_features = num_features
        self.in_channels = in_channels

        # Learnable SNR thresholds
        if snr_thresholds is None:
            snr_thresholds = [0.0, 5.0, 10.0, 15.0]  # Default thresholds in dB

        self.register_buffer('snr_thresholds', torch.tensor(snr_thresholds))

        # Feature projection layers
        self.projections = nn.ModuleList([
            nn.Conv2d(ch, ch, kernel_size=1)
            for ch in in_channels
        ])

    def forward(self, features, snr):
        """
        Forward pass with dynamic feature selection.

        Args:
            features (list): List of feature maps
            snr (torch.Tensor): SNR values [B] or [B, 1]

        Returns:
            list: Dynamically selected and weighted features
        """
        if snr.dim() == 1:
            snr = snr.unsqueeze(-1)

        B = features[0].size(0)

        # Determine which features to keep based on SNR
        # snr_thresholds: [num_features]
        # Compare each SNR value with thresholds
        snr_expanded = snr.expand(-1, self.num_features)  # [B, num_features]
        thresholds_expanded = self.snr_thresholds.unsqueeze(0).expand(B, -1)  # [B, num_features]

        # Binary mask: 1 if SNR >= threshold, 0 otherwise
        mask = (snr_expanded >= thresholds_expanded).float()  # [B, num_features]
        mask = mask.unsqueeze(-1).unsqueeze(-1)  # [B, num_features, 1, 1]

        # Apply projection and masking
        weighted_features = []
        for i, (feat, proj) in enumerate(zip(features, self.projections)):
            feat_proj = proj(feat)
            mask_i = mask[:, i:i+1, :, :]  # [B, 1, 1, 1]
            feat_weighted = feat_proj * mask_i
            weighted_features.append(feat_weighted)

        return weighted_features


if __name__ == '__main__':
    # Test FIM modules
    batch_size = 4
    in_channels = [96, 192, 384, 768]
    features = [
        torch.randn(batch_size, 96, 56, 56),
        torch.randn(batch_size, 192, 28, 28),
        torch.randn(batch_size, 384, 14, 14),
        torch.randn(batch_size, 768, 7, 7)
    ]
    snr = torch.randn(batch_size) * 10 + 10  # Random SNR around 10 dB

    # Test basic FIM
    fim = FeatureImportanceModule(in_channels)
    weighted = fim(features, snr)
    print(f"FIM output shapes: {[w.shape for w in weighted]}")

    # Test channel-adaptive FIM
    cfim = ChannelAdaptiveFIM(in_channels)
    weighted_c = cfim(features, snr)
    print(f"Channel-Adaptive FIM output shapes: {[w.shape for w in weighted_c]}")

    # Test dynamic FIM
    dfim = DynamicFIM(in_channels)
    weighted_d = dfim(features, snr)
    print(f"Dynamic FIM output shapes: {[w.shape for w in weighted_d]}")
