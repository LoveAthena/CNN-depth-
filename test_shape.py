import torch
from models.depth_net import CoarseNetwork

model = CoarseNetwork()
x = torch.randn(1, 3, 228, 304)
print(f"输入形状: {x.shape}")

# 逐层计算
print("\n逐层形状变化:")
x = model.features[0](x)  # Conv2d
print(f"conv1: {x.shape}")
x = model.features[1](x)  # ReLU
print(f"relu1: {x.shape}")
x = model.features[2](x)  # MaxPool
print(f"pool1: {x.shape}")

x = model.features[3](x)  # Conv2d
print(f"conv2: {x.shape}")
x = model.features[4](x)  # ReLU
print(f"relu2: {x.shape}")
x = model.features[5](x)  # MaxPool
print(f"pool2: {x.shape}")

x = model.features[6](x)  # Conv2d
print(f"conv3: {x.shape}")
x = model.features[7](x)  # ReLU
print(f"relu3: {x.shape}")

x = model.features[8](x)  # Conv2d
print(f"conv4: {x.shape}")
x = model.features[9](x)  # ReLU
print(f"relu4: {x.shape}")

x = model.features[10](x)  # Conv2d
print(f"conv5: {x.shape}")
x = model.features[11](x)  # ReLU
print(f"relu5: {x.shape}")

print(f"\n最终特征图: {x.shape}")
print(f"展平后维度: {x.shape[1] * x.shape[2] * x.shape[3]}")