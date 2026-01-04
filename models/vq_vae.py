import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Vector Quantization layer with Straight-Through Estimator (STE).
    Implements the quantization operation from VQ-VAE.

    Args:
        num_embeddings (int): Number of codebook vectors (e.g., 256)
        embedding_dim (int): Dimension of each codebook vector (e.g., 128)
        commitment_cost (float): Weight for commitment loss
    """

    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        # Initialize codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, inputs):
        """
        Forward pass with STE.

        Args:
            inputs (torch.Tensor): Input features [B, C, H, W] or [B, H*W, C]

        Returns:
            quantized (torch.Tensor): Quantized features
            perplexity (float): Perplexity of the codebook usage
            encodings (torch.Tensor): One-hot encodings
            indices (torch.Tensor): Codebook indices
        """
        # Reshape input to [B, H*W, C] if needed
        if inputs.dim() == 4:
            input_shape = inputs.shape
            B, C, H, W = input_shape
            inputs_flat = inputs.permute(0, 2, 3, 1).contiguous().view(-1, C)
        else:
            input_shape = None
            inputs_flat = inputs

        # Calculate distances to codebook vectors
        # dist[i, j] = ||inputs[i] - codebook[j]||^2
        embedding_weights = self.embedding.weight.t()  # [embedding_dim, num_embeddings]

        # ||input||^2 - 2 * input @ codebook + ||codebook||^2
        inputs_sq = torch.sum(inputs_flat ** 2, dim=1, keepdim=True)  # [B*H*W, 1]
        codebook_sq = torch.sum(embedding_weights ** 2, dim=0, keepdim=True)  # [1, num_embeddings]
        distance = inputs_sq - 2 * torch.matmul(inputs_flat, embedding_weights) + codebook_sq

        # Find nearest codebook entries
        indices = torch.argmin(distance, dim=1)  # [B*H*W]
        encodings = F.one_hot(indices, self.num_embeddings).float()  # [B*H*W, num_embeddings]

        # Quantize
        quantized_flat = torch.matmul(encodings, self.embedding.weight)  # [B*H*W, embedding_dim]

        # Reshape back to original shape
        if input_shape is not None:
            quantized = quantized_flat.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        else:
            quantized = quantized_flat

        # Compute perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        # Straight-Through Estimator (STE)
        # Decoder receives quantized values, but gradients flow to inputs
        quantized_st = inputs + (quantized - inputs).detach()

        return quantized_st, perplexity, encodings, indices

    def get_codebook_entry(self, indices):
        """
        Get codebook entries for given indices.

        Args:
            indices (torch.Tensor): Codebook indices [B*H*W] or [B, H, W]

        Returns:
            torch.Tensor: Codebook entries
        """
        if indices.dim() > 1:
            indices_flat = indices.view(-1)
        else:
            indices_flat = indices

        quantized = self.embedding(indices_flat)

        if indices.dim() > 1:
            B, H, W = indices.shape
            C = self.embedding_dim
            quantized = quantized.view(B, H, W, C)

        return quantized


class VQVAE(nn.Module):
    """
    Complete VQ-VAE module with encoder, quantization, and decoder projections.
    Codebook size: 256 x 128 (num_embeddings=256, embedding_dim=128)

    Args:
        in_channels (int): Number of input channels
        hidden_channels (int): Number of hidden channels
        num_embeddings (int): Number of codebook vectors (256)
        embedding_dim (int): Dimension of codebook vectors (128)
        commitment_cost (float): Weight for commitment loss
    """

    def __init__(self, in_channels=768, hidden_channels=256, num_embeddings=1024,
                 embedding_dim=256, commitment_cost=0.25):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # Encoder projection
        self.encoder_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, embedding_dim, kernel_size=3, padding=1)
        )

        # Vector quantization
        self.vq_layer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)

        # Decoder projection
        self.decoder_proj = nn.Sequential(
            nn.Conv2d(embedding_dim, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
        )

    def encode(self, x):
        """Encode input features to latent space."""
        z = self.encoder_proj(x)
        return z

    def decode(self, z):
        """Decode latent features back to feature space."""
        x_recon = self.decoder_proj(z)
        return x_recon

    def forward(self, x):
        """
        Forward pass through VQ-VAE.

        Args:
            x (torch.Tensor): Input features [B, C, H, W]

        Returns:
            recon (torch.Tensor): Reconstructed features
            perplexity (float): Codebook perplexity
            loss (torch.Tensor): VQ loss (codebook_loss + commitment_loss)
        """
        # Encode
        z = self.encode(x)

        # Quantize
        quantized, perplexity, encodings, indices = self.vq_layer(z)

        # Decode
        x_recon = self.decode(quantized)

        # Compute VQ losses
        # Codebook loss: move codebook towards encoder output
        codebook_loss = F.mse_loss(quantized.detach(), z)

        # Commitment loss: move encoder output towards codebook
        commitment_loss = F.mse_loss(z, quantized.detach())

        # Total VQ loss (only codebook loss affects codebook, commitment loss affects encoder)
        vq_loss = codebook_loss + self.vq_layer.commitment_cost * commitment_loss

        return x_recon, perplexity, vq_loss

    def get_quantized_indices(self, x):
        """
        Get quantized indices for transmission.

        Args:
            x (torch.Tensor): Input features [B, C, H, W]

        Returns:
            indices (torch.Tensor): Quantized indices [B, H, W]
        """
        z = self.encode(x)
        _, _, _, indices = self.vq_layer(z)

        # Reshape indices
        B, C, H, W = x.shape
        indices = indices.view(B, H, W)

        return indices

    def decode_from_indices(self, indices):
        """
        Decode from quantized indices (receiver side).

        Args:
            indices (torch.Tensor): Quantized indices [B, H, W]

        Returns:
            torch.Tensor: Decoded features
        """
        # Get codebook entries
        quantized = self.vq_layer.get_codebook_entry(indices)

        # Decode
        if quantized.dim() == 4:
            quantized = quantized.permute(0, 3, 1, 2)  # [B, C, H, W]
        x_recon = self.decode(quantized)

        return x_recon


class ResidualVQ(nn.Module):
    """
    Residual Vector Quantization for higher representation capacity.
    Uses multiple codebooks to progressively quantize residuals.

    Args:
        num_codebooks (int): Number of residual codebooks
        num_embeddings (int): Number of embeddings per codebook
        embedding_dim (int): Dimension of embeddings
        commitment_cost (float): Commitment cost
    """

    def __init__(self, num_codebooks=4, num_embeddings=256, embedding_dim=128,
                 commitment_cost=0.25):
        super().__init__()

        self.num_codebooks = num_codebooks

        # Multiple VQ layers for residual quantization
        self.vq_layers = nn.ModuleList([
            VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
            for _ in range(num_codebooks)
        ])

    def forward(self, z):
        """
        Forward pass with residual quantization.

        Args:
            z (torch.Tensor): Input features [B, C, H, W]

        Returns:
            quantized (torch.Tensor): Quantized features
            perplexities (list): Perplexity for each codebook
            all_indices (list): Indices for each codebook
        """
        quantized = 0
        residual = z
        perplexities = []
        all_indices = []

        for vq_layer in self.vq_layers:
            q, perplexity, _, indices = vq_layer(residual)
            quantized = quantized + q
            residual = residual - q.detach()  # Detach for residual computation
            perplexities.append(perplexity)
            all_indices.append(indices)

        return quantized, perplexities, all_indices


if __name__ == '__main__':
    # Test VQ-VAE
    batch_size = 4
    in_channels = 768
    H, W = 7, 7

    x = torch.randn(batch_size, in_channels, H, W)

    # Test VQ-VAE
    vq_vae = VQVAE(in_channels=in_channels, num_embeddings=256, embedding_dim=128)
    recon, perplexity, vq_loss = vq_vae(x)

    print(f"Input shape: {x.shape}")
    print(f"Reconstruction shape: {recon.shape}")
    print(f"Perplexity: {perplexity.item():.4f}")
    print(f"VQ Loss: {vq_loss.item():.4f}")

    # Test quantization indices
    indices = vq_vae.get_quantized_indices(x)
    print(f"Indices shape: {indices.shape}")

    # Test decoding from indices
    decoded = vq_vae.decode_from_indices(indices)
    print(f"Decoded shape: {decoded.shape}")

    # Test Residual VQ
    res_vq = ResidualVQ(num_codebooks=4, num_embeddings=256, embedding_dim=128)
    z = torch.randn(batch_size, 128, H, W)
    quantized, perplexities, all_indices = res_vq(z)
    print(f"\nResidual VQ quantized shape: {quantized.shape}")
    print(f"Number of codebooks used: {len(perplexities)}")
