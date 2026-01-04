import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PatchExpanding(nn.Module):
    """Patch Expanding layer for upsampling."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, 2 * dim, bias=False)

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            x: [B, C//2, 2H, 2W]
        """
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # B, H, W, C
        x = self.norm(x)
        x = self.expand(x)  # B, H, W, 2C

        B, H, W, C = x.shape
        x = x.view(B, H, W, 2, 2, C // 4)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, 2 * H, 2 * W, C // 4)
        x = x.permute(0, 3, 1, 2)  # B, C//2, 2H, 2W

        return x


class SwinDecoderBlock(nn.Module):
    """Swin Transformer Block for Decoder."""

    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4.,
                 qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        from .swin_encoder import WindowAttention, SwinMLP, window_partition, window_reverse

        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size, num_heads, qkv_bias, attn_drop, proj_drop=drop
        )

        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = SwinMLP(dim, mlp_hidden_dim, dropout=drop)

    def forward(self, x):
        from .swin_encoder import window_partition, window_reverse

        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # B, H, W, C

        # Pad if needed
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))

        _, Hp, Wp, _ = x.shape

        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # Attention
        attn_windows = self.attn(x_windows)

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        # Reverse shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # Remove padding
        x = x[:, :H, :W, :]

        # Residual + MLP
        x = x.permute(0, 3, 1, 2)  # B, C, H, W

        # MLP
        x_mlp = x.permute(0, 2, 3, 1)
        x_mlp = self.mlp(self.norm2(x_mlp))
        x_mlp = x_mlp.permute(0, 3, 1, 2)

        x = x + x_mlp

        return x


class DecoderLayer(nn.Module):
    """Decoder layer with upsampling and transformer blocks."""

    def __init__(self, dim, depth, num_heads, window_size=7, mlp_ratio=4.,
                 qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.dim = dim
        self.depth = depth

        # Upsample first
        self.upsample = PatchExpanding(dim)

        # Then process with Swin blocks
        self.blocks = nn.ModuleList([
            SwinDecoderBlock(
                dim=dim // 2,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop
            )
            for i in range(depth)
        ])

    def forward(self, x, skip=None):
        """
        Args:
            x: [B, C, H, W]
            skip: Skip connection from encoder (optional)
        Returns:
            x: [B, C//2, 2H, 2W]
        """
        # Upsample
        x = self.upsample(x)

        # Add skip connection if provided
        if skip is not None:
            x = x + skip

        # Process with Swin blocks
        for blk in self.blocks:
            x = blk(x)

        return x


class ConvDecoder(nn.Module):
    """Convolutional Decoder using transposed convolutions."""

    def __init__(self, in_channels=768, out_channels=1):
        super().__init__()

        self.decoder = nn.Sequential(
            # Stage 4: 7x7 -> 14x14
            nn.ConvTranspose2d(in_channels, 384, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),

            # Stage 3: 14x14 -> 28x28
            nn.ConvTranspose2d(384, 192, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),

            # Stage 2: 28x28 -> 56x56
            nn.ConvTranspose2d(192, 96, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),

            # Stage 1: 56x56 -> 224x224
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(48, out_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.decoder(x)


class SwinDecoder(nn.Module):
    """
    Hierarchical Swin Decoder with skip connections.

    Args:
        embed_dim (int): Base embedding dimension
        depths (list): Number of blocks in each decoder stage
        num_heads (list): Number of attention heads in each stage
        window_size (int): Window size for attention
        in_channels (int): Input channels (highest level features)
        out_channels (int): Output channels (1 for SAR images)
    """

    def __init__(self, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, in_channels=768, out_channels=1):
        super().__init__()

        self.embed_dim = embed_dim
        self.depths = depths
        self.num_heads = num_heads

        # Initial projection to match dimensions
        self.input_proj = nn.Conv2d(in_channels, int(embed_dim * 2 ** 3), kernel_size=1)

        # Decoder layers (reversed order)
        self.layers = nn.ModuleList()
        for i_layer in reversed(range(len(depths))):
            layer = DecoderLayer(
                dim=int(embed_dim * 2 ** (i_layer + 1)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=4.,
                qkv_bias=True,
                drop=0.,
                attn_drop=0.
            )
            self.layers.append(layer)

        # Final projection to output
        self.final_proj = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(embed_dim // 2, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, features, skip_features=None):
        """
        Forward pass with optional skip connections.

        Args:
            features (list): Multi-scale features from encoder [highest to lowest]
            skip_features (list): Skip connections from encoder [optional]

        Returns:
            torch.Tensor: Reconstructed image [B, 1, 224, 224]
        """
        # Start with the deepest feature
        x = features[-1]
        x = self.input_proj(x)

        # Apply decoder layers
        for i, layer in enumerate(self.layers):
            # Get skip connection if available
            skip_idx = len(features) - 2 - i
            skip = skip_features[skip_idx] if skip_features is not None and skip_idx >= 0 else None

            x = layer(x, skip)

        # Final projection
        x = self.final_proj(x)

        return x


class HybridDecoder(nn.Module):
    """
    Hybrid Decoder combining Swin Transformer and CNN for efficient reconstruction.

    Args:
        in_channels (int): Input feature channels
        out_channels (int): Output channels (1 for SAR)
        use_swin (bool): Whether to use Swin blocks or CNN
    """

    def __init__(self, in_channels=768, out_channels=1, use_swin=True):
        super().__init__()

        self.use_swin = use_swin

        if use_swin:
            # Use Swin decoder
            self.decoder = SwinDecoder(
                embed_dim=96,
                depths=[2, 2, 2, 2],
                num_heads=[3, 6, 12, 24],
                window_size=7,
                in_channels=in_channels,
                out_channels=out_channels
            )
        else:
            # Use convolutional decoder
            self.decoder = ConvDecoder(
                in_channels=in_channels,
                out_channels=out_channels
            )

    def forward(self, features, skip_features=None):
        return self.decoder(features, skip_features)


if __name__ == '__main__':
    # Test decoders
    batch_size = 4

    # Multi-scale features
    features = [
        torch.randn(batch_size, 96, 56, 56),
        torch.randn(batch_size, 192, 28, 28),
        torch.randn(batch_size, 384, 14, 14),
        torch.randn(batch_size, 768, 7, 7)
    ]

    # Test Conv Decoder
    conv_decoder = ConvDecoder(in_channels=768, out_channels=1)
    out_conv = conv_decoder(features[-1])
    print(f"Conv Decoder output shape: {out_conv.shape}")

    # Test Swin Decoder
    swin_decoder = SwinDecoder(in_channels=768, out_channels=1)
    out_swin = swin_decoder(features)
    print(f"Swin Decoder output shape: {out_swin.shape}")

    # Test Hybrid Decoder
    hybrid_decoder = HybridDecoder(in_channels=768, out_channels=1, use_swin=True)
    out_hybrid = hybrid_decoder(features)
    print(f"Hybrid Decoder output shape: {out_hybrid.shape}")
