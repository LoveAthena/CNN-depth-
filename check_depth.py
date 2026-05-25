import sys
sys.path.append('.')

from config import Config
from data.dataset import NYUDepthDataset

cfg = Config()
cfg.BATCH_SIZE = 1

print("加载数据集...")
dataset = NYUDepthDataset(cfg, split='train', transform=None)

print(f"\n检查前5个样本:")
for i in range(5):
    img, depth = dataset[i]
    print(f"\n样本 {i}:")
    print(f"  图像 shape: {img.shape}")
    print(f"  图像范围: [{img.min():.3f}, {img.max():.3f}]")
    print(f"  深度 shape: {depth.shape}")
    print(f"  深度范围: [{depth.min():.3f}, {depth.max():.3f}]")
    print(f"  深度是否有0: {(depth == 0).any()}")
    print(f"  深度是否有负数: {(depth < 0).any()}")