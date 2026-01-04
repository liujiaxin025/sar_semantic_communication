# SAR 图像语义通信系统

基于 PyTorch 的 SAR（合成孔径雷达）图像语义通信系统实现。

## 系统架构

该系统实现了完整的语义通信流程，包括以下核心组件：

### 1. Encoder（编码器）
- **Swin Transformer 骨干网络**
- 单通道输入（适用于 SAR 图像）
- 多尺度特征提取
- 224×224 图像输入

### 2. FIM（特征重要性模块）
- 基于信噪比（SNR）的自适应特征加权
- 三种实现：
  - `FeatureImportanceModule`：基础版本
  - `ChannelAdaptiveFIM`：信道自适应版本
  - `DynamicFIM`：动态特征选择版本

### 3. VQ-VAE（矢量量化）
- 码本大小：256×128
- STE（Straight-Through Estimator）梯度处理
- 支持残差量化（Residual VQ）

### 4. Decoder（解码器）
- 层级 Swin Transformer 解码器
- 支持跳跃连接
- 输出单通道重构图像

### 5. 信道模拟
- AWGN（加性高斯白噪声）信道
- 可配置 SNR 范围
- 支持固定和随机 SNR

### 6. 损失函数
- MSE（均方误差）损失
- Codebook Loss（码本损失）
- Commitment Loss（承诺损失）
- PSNR 和 SSIM 评估指标

## 项目结构

```
sar_semantic_communication/
├── configs/              # 配置文件
│   └── default.yaml
├── dataset/              # 数据集加载器
│   ├── __init__.py
│   └── ssdd_dataset.py
├── models/               # 模型定义
│   ├── __init__.py
│   ├── swin_encoder.py   # Swin Transformer Encoder
│   ├── fim.py            # Feature Importance Module
│   ├── vq_vae.py         # VQ-VAE Codebook
│   └── decoder.py        # Decoder
├── utils/                # 工具函数
│   ├── __init__.py
│   └── losses.py         # 损失函数和指标
├── checkpoints/          # 模型检查点（自动创建）
├── main.py              # 主训练脚本
├── train.py             # 训练逻辑
├── requirements.txt     # 依赖项
└── README.md            # 本文件
```

## 安装

1. 克隆项目：
```bash
cd sar_semantic_communication
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 准备 SSDD 数据集：
   - 下载 [SSDD 数据集](https://github.com/LeiZhangShadow/SSDD-dddetection)
   - 将数据集组织为以下结构：
     ```
     SSDD/
     ├── train/
     │   ├── image1.png
     │   ├── image2.png
     │   └── ...
     ├── val/
     │   └── ...
     └── test/
         └── ...
     ```

## 使用方法

### 基础训练

```bash
python main.py --data_dir /path/to/SSDD --batch_size 8 --epochs 100
```

### 使用配置文件

```bash
python main.py --config configs/default.yaml
```

### 自定义参数训练

```bash
python main.py \
    --data_dir /path/to/SSDD \
    --batch_size 16 \
    --epochs 200 \
    --lr 0.0001 \
    --snr_min 0 \
    --snr_max 20 \
    --val_snr 10
```

### 测试模型

```bash
python main.py --test_only --resume checkpoints/best_model.pth
```

## 参数说明

### 数据参数
- `--data_dir`: SSDD 数据集路径
- `--img_size`: 输入图像大小（默认：224）

### 训练参数
- `--batch_size`: 批次大小（默认：8）
- `--epochs`: 训练轮数（默认：100）
- `--lr`: 学习率（默认：1e-4）
- `--num_workers`: 数据加载线程数（默认：4）

### 模型参数
- `--embed_dim`: Swin Transformer 嵌入维度（默认：96）
- `--num_vq_embeddings`: 码本向量数量（默认：256）
- `--vq_embedding_dim`: 码本向量维度（默认：128）

### 损失权重
- `--mse_weight`: MSE 损失权重（默认：1.0）
- `--codebook_weight`: 码本损失权重（默认：1.0）

### 信道参数
- `--snr_min`: 最小 SNR（dB，默认：0）
- `--snr_max`: 最大 SNR（dB，默认：20）
- `--val_snr`: 验证 SNR（dB，默认：10）

### 系统参数
- `--seed`: 随机种子（默认：42）
- `--checkpoint_dir`: 检查点保存目录（默认：./checkpoints）
- `--log_dir`: TensorBoard 日志目录（默认：./runs）
- `--save_freq`: 保存检查点频率（默认：每 10 轮）

## 监控训练

使用 TensorBoard 监控训练过程：

```bash
tensorboard --logdir runs
```

## 模型架构细节

### Encoder（编码器）
```python
Input: [B, 1, 224, 224]  # 单通道 SAR 图像
  ↓
Swin Transformer (4 stages)
  ↓
Multi-scale Features: [
  [B, 96, 56, 56],   # Stage 1
  [B, 192, 28, 28],  # Stage 2
  [B, 384, 14, 14],  # Stage 3
  [B, 768, 7, 7]     # Stage 4
]
```

### FIM（特征重要性模块）
```python
Features + SNR → Importance Weights → Weighted Features
```

### VQ-VAE（矢量量化）
```python
Input Features [B, 768, 7, 7]
  ↓
Encoder Projection [B, 128, 7, 7]
  ↓
Vector Quantization (Codebook: 256×128)
  ↓
Quantized Features [B, 128, 7, 7]
  ↓
Decoder Projection [B, 768, 7, 7]
```

### Decoder（解码器）
```python
Input Features [B, 768, 7, 7]
  ↓
Hierarchical Swin Decoder (with upsampling)
  ↓
Output: [B, 1, 224, 224]  # 重构的 SAR 图像
```

## 评估指标

- **MSE Loss**: 重构误差
- **PSNR**: 峰值信噪比（越高越好）
- **SSIM**: 结构相似性指数（越接近 1 越好）
- **Perplexity**: 码本利用率（越高越好）

## 性能优化建议

1. **批次大小**：根据 GPU 内存调整，建议 8-16
2. **学习率**：建议从 1e-4 开始，使用 Cosine 退火
3. **SNR 范围**：训练时使用较宽范围（0-20 dB），验证使用固定 SNR
4. **码本大小**：可根据任务复杂度调整（默认 256×128）
5. **混合精度训练**：可使用 `torch.cuda.amp` 加速训练

## 已知问题

- 码本利用率可能较低，建议使用 Residual VQ 或 EMA 更新
- 训练初期 MSE 损失可能不稳定，建议预热阶段使用较小的 codebook_weight

## 引用

如果您使用此代码，请引用相关论文：

```bibtex
@article{swin,
  title={Swin Transformer: Hierarchical Vision Transformer using Shifted Windows},
  author={Liu, Ze and Lin, Yutong and Cao, Yue and Hu, Han and Wei, Yixuan and Zhang, Zheng and Lin, Stephen and Guo, Baining},
  journal={arXiv preprint arXiv:2103.14030},
  year={2021}
}

@article{vqvae,
  title={Neural Discrete Representation Learning},
  author={Oord, Aaron van den and Vinyals, Oriol and Kavukcuoglu, Koray},
  journal={arXiv preprint arXiv:1711.00937},
  year={2017}
}
```

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交 Issue 或 Pull Request。
