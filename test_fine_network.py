# """
# 独立测试细网络 - 不需要先训练粗网络
# """
import torch
import torch.nn as nn
import sys
sys.path.append('.')

from config import Config
from models.depth_net import FineNetwork, ScaleInvariantLoss
from data.dataset import get_loaders

def test_fine_network():
    """独立测试细网络，使用随机生成的粗深度图"""
    
    cfg = Config()
    device = torch.device('cpu')
    
    print("=" * 60)
    print("独立测试细网络")
    print("=" * 60)
    
    # 1. 创建细网络
    print("\n1. 创建细网络...")
    fine_net = FineNetwork().to(device)
    print(f"   参数量: {sum(p.numel() for p in fine_net.parameters()):,}")
    
    # 2. 创建损失函数
    criterion = ScaleInvariantLoss(lambda_param=cfg.LAMBDA)
    
    # 3. 创建优化器
    optimizer = torch.optim.SGD(fine_net.parameters(), lr=0.001, momentum=0.9)
    
    # 4. 加载数据（只需要图像和真实深度）
    print("\n2. 加载数据...")
    train_loader, test_loader = get_loaders(cfg)
    
    # 5. 获取一个batch的真实数据
    images, true_depths = next(iter(train_loader))
    images = images.to(device)
    true_depths = true_depths.to(device)
    
    print(f"   图像形状: {images.shape}")
    print(f"   真实深度形状: {true_depths.shape}")
    
    # 6. 创建模拟的粗深度图（作为细网络的输入）
    # 方案A：使用随机噪声 + 平滑
    print("\n3. 创建模拟粗深度图...")
    batch_size = images.shape[0]
    coarse_depth = torch.rand(batch_size, 1, 55, 74).to(device) * 0.5 + 0.25
    # 添加一些平滑，模拟粗网络输出
    coarse_depth = torch.nn.functional.avg_pool2d(coarse_depth, kernel_size=3, padding=1, stride=1)
    
    print(f"   模拟粗深度形状: {coarse_depth.shape}")
    print(f"   模拟粗深度范围: [{coarse_depth.min():.3f}, {coarse_depth.max():.3f}]")
    
    # 7. 测试前向传播
    print("\n4. 测试前向传播...")
    with torch.no_grad():
        fine_out = fine_net(images, coarse_depth)
    print(f"   细网络输出形状: {fine_out.shape}")
    print(f"   输出范围: [{fine_out.min():.3f}, {fine_out.max():.3f}]")
    
    # 8. 测试一个训练步骤
    print("\n5. 测试一个训练步骤...")
    fine_net.train()
    optimizer.zero_grad()
    
    # 前向传播
    fine_out = fine_net(images, coarse_depth)
    
    # 计算损失（与真实深度比较）
    loss = criterion(fine_out, true_depths)
    print(f"   损失值: {loss.item():.6f}")
    
    # 反向传播
    loss.backward()
    optimizer.step()
    print(f"   ✅ 反向传播成功！")
    
    # 9. 测试多个epoch
    print("\n6. 测试多个epoch...")
    fine_net.train()
    for epoch in range(3):
        total_loss = 0
        for i, (images, true_depths) in enumerate(train_loader):
            if i >= 50:  # 只测试50个batch
                break
                
            images = images.to(device)
            true_depths = true_depths.to(device)
            
            # 生成模拟粗深度
            coarse_depth = torch.rand(images.shape[0], 1, 55, 74).to(device) * 0.5 + 0.25
            
            optimizer.zero_grad()
            fine_out = fine_net(images, coarse_depth)
            loss = criterion(fine_out, true_depths)
            
            if torch.isnan(loss):
                print(f"   Epoch {epoch+1}: NaN detected at batch {i}")
                break
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / (i+1)
        print(f"   Epoch {epoch+1}: 平均损失 = {avg_loss:.6f}")
    
    print("\n" + "=" * 60)
    print("✅ 细网络独立测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    test_fine_network()