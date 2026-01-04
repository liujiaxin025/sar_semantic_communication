# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **SAR (Synthetic Aperture Radar) Image Semantic Communication System** built with PyTorch. The system implements a complete semantic communication pipeline that compresses SAR images at the transmitter, transmits them through a noisy channel, and reconstructs them at the receiver.

## Core Architecture

The system follows a 5-stage pipeline:

1. **Encoder**: Swin Transformer extracts multi-scale features from input SAR images
   - Input: [B, 1, 224, 224] single-channel SAR images
   - Output: 4 feature maps at different resolutions [96, 192, 384, 768 channels]

2. **FIM (Feature Importance Module)**: Channel-aware adaptive feature weighting based on SNR
   - Located in `models/fim.py`
   - Three variants: `FeatureImportanceModule`, `ChannelAdaptiveFIM`, `DynamicFIM`

3. **VQ-VAE (Vector Quantization)**: Discrete semantic codebook for compression
   - Default codebook: 1024×256 (modified from original 256×128)
   - Uses Straight-Through Estimator (STE) for gradients
   - Located in `models/vq_vae.py:120`

4. **Channel Simulation**: AWGN (Additive White Gaussian Noise) channel
   - Configurable SNR range (default: 0-20 dB)
   - Implemented in `train.py:17-86`

5. **Decoder**: Hierarchical Swin Transformer with skip connections
   - Reconstructs [B, 1, 224, 224] SAR images
   - Located in `models/decoder.py`

### Key Training Components

- **Model**: `SARSemanticCommunicationSystem` in `train.py:88-187`
- **Loss Function**: `SemanticCommunicationLoss` in `utils/losses.py:6-82`
  - MSE loss (reconstruction)
  - Codebook loss (VQ-VAE)
  - Optional perceptual loss
- **Metrics**: PSNR, SSIM, Perplexity

## Dataset

The project uses **SSDD (SAR Ship Detection Dataset)**. The dataset loader (`dataset/ssdd_dataset.py`) has been recently modified to auto-detect and support multiple formats:

1. **Official-SSDD-OPEN format**: Supports the official dataset structure at `dataset/Official-SSDD-OPEN/BBox_RBox_PSeg_SSDD/coco_style/images/{train,test}/`
2. **Simple format**: Supports `root_dir/{train,val,test}/` structure
3. **Automatic validation split**: If no val directory exists, splits 10% from training set

**Note**: The dataset contains 22,274 SAR images in JPG format with VOC/COCO annotations (annotations not used for semantic communication task).

## Common Commands

### Training

```bash
# Basic training
python main.py --data_dir /path/to/SSDD --batch_size 8 --epochs 100

# With config file
python main.py --config configs/default.yaml

# Resume from checkpoint
python main.py --resume checkpoints/best_model.pth

# Testing only
python main.py --test_only --resume checkpoints/best_model.pth
```

### Configuration

All parameters can be set via:
1. Command-line arguments (see `main.py:21-85`)
2. YAML config file in `configs/default.yaml`

**Important parameters**:
- `--data_dir`: Path to SSDD dataset (auto-detects format)
- `--num_vq_embeddings`: Codebook size (default: 256, modified to 1024 in vq_vae.py)
- `--vq_embedding_dim`: Codebook vector dimension (default: 128, modified to 256)
- `--embed_dim`: Swin Transformer base dimension (default: 96)
- `--snr_min` / `--snr_max`: Training SNR range in dB (default: 0-20)

### Monitoring

```bash
tensorboard --logdir runs
```

### Testing the Dataset Loader

```bash
python dataset/ssdd_dataset.py
```

This will auto-detect the dataset format and print statistics about train/val/test splits.

## Important Implementation Details

### VQ-VAE Codebook

The VQ-VAE has been modified to use a **1024×256 codebook** (line 120 of `models/vq_vae.py`). This is different from the README which states 256×128. The codebook:
- Uses uniform initialization `[-1/num_embeddings, 1/num_embeddings]`
- Trains via two losses:
  - `codebook_loss`: Moves codebook toward encoder outputs
  - `commitment_loss`: Moves encoder toward codebook
- Returns perplexity to measure codebook utilization

### Multi-Scale Feature Flow

```
Input [B, 1, 224, 224]
  ↓ SwinEncoder
Features: [B, 96, 56, 56], [B, 192, 28, 28], [B, 384, 14, 14], [B, 768, 7, 7]
  ↓ FIM (weighted by SNR)
Weighted Features
  ↓ VQ-VAE (only on highest level 768→256)
Quantized Features
  ↓ AWGN Channel
Noisy Features
  ↓ SwinDecoder (with skip connections)
Output [B, 1, 224, 224]
```

### Model Instantiation

When creating the model, ensure all components match dimensions:

```python
model = SARSemanticCommunicationSystem(
    embed_dim=96,                          # Base Swin dimension
    num_vq_embeddings=1024,                # Codebook size (modified)
    vq_embedding_dim=256                   # Codebook vector dim (modified)
)
```

The VQ-VAE input channels must match the highest encoder output (768 = embed_dim × 2³).

## Known Issues

- **Codebook utilization**: Can be low; consider using `ResidualVQ` or EMA updates
- **Training instability**: Early epochs may show unstable MSE loss; consider warmup with smaller `codebook_weight`
- **Dataset format**: The loader now auto-detects format, but ensure your data directory structure matches one of the supported formats

## File Structure

```
models/
├── swin_encoder.py    # Swin Transformer encoder (window attention, patch merging)
├── fim.py             # Feature importance modules
├── vq_vae.py          # Vector quantization (1024×256 codebook)
├── decoder.py         # Swin/CNN/hybrid decoders
└── __init__.py

dataset/
└── ssdd_dataset.py    # Multi-format SSDD loader with auto-detection

utils/
└── losses.py          # Loss functions and metrics (PSNR, SSIM, codebook utilization)

train.py               # Core training logic, AWGN channel, model definition
main.py                # CLI interface with argument parsing
configs/default.yaml   # Default configuration
```

## Testing Models

All model files have `if __name__ == '__main__'` blocks for testing:

```bash
python models/swin_encoder.py    # Test encoder feature extraction
python models/vq_vae.py          # Test VQ-VAE quantization
python models/decoder.py         # Test decoder reconstruction
python utils/losses.py           # Test loss functions and metrics
```
