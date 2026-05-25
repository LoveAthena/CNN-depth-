import torch
import torch.nn as nn

class ScaleInvariantLoss(nn.Module):
    
    #  尺度不变损失函数的实现
    # 论文公式(4)的实现：L = (1/n)Σd² - (λ/n²)(Σd)²
    # 其中 d = log(y_pred) - log(y_true)
    #  
    # 这个损失函数让模型关注相对深度关系，而不是绝对深度值

    def __init__(self,lambda_param=0.5):
        super(ScaleInvariantLoss,self).__init__()
        # 保存λ参数，供forward方法使用
        self.lambda_param=lambda_param

#         计算尺度不变损失
        
#         参数:
#             pred: 模型预测的深度图 [batch, 1, height, width]
#             target: 真实的深度图 [batch, 1, height, width]
#             mask: 可选，标记有效像素（1=有效，0=无效）
        
#         返回:
#             loss: 标量损失值
# ----- 第1步：空张量检查（防御性编程）-----
    # 如果预测或目标为空，返回0损失，避免后续计算出错
    def forward(self,pred,target,mask=None):
        if pred.numel() == 0 or target.numel() == 0:
            print(f"Warning: Empty tensor - pred shape: {pred.shape}, target shape: {target.shape}")
            return torch.tensor(0.0, requires_grad=True)
        
        # ----- 第2步：形状匹配检查 -----
        # 如果预测和目标的形状不同，自动调整目标的尺寸
        if pred.shape != target.shape:
            print(f"Shape mismatch - pred: {pred.shape}, target: {target.shape}")
            # 调整 target 到 pred 的形状
            target = torch.nn.functional.interpolate(
                target, size=pred.shape[2:], mode='bilinear', align_corners=False
            )
        
         # ----- 第3步：计算对数差值 d ----- 论文上的表现
        # 注意：这里没有clamp，如果pred是负数，log会变成nan
        # 加1e-6是为了防止log(0)的情况
        log_pred = torch.log(pred + 1e-6)  # log(预测值)
        log_target = torch.log(target + 1e-6)  # log(真实值)
        d = log_pred - log_target


        # ----- 第4步：应用mask（如果有）-----
        # mask中值为0的位置表示无效像素（如深度缺失区域）
        if mask is not None:
            d=d[mask>0]
        
        # ----- 第5步：计算损失 -----
        n=d.numel()  # 有效像素的总数量
         # term1 = (1/n) * Σ(d²)  逐像素误差项
         # term2 = (λ/n²) * (Σd)²  全局尺度偏差惩罚项
         # 最终损失 = term1 - term2
        # 减去term2是为了鼓励模型学习尺度不变性
        # loss = term1 - term2   下面就是整个计算的解释
        loss=torch.sum(d**2)/n-(self.lambda_param/(n**2))*(torch.sum(d))**2
        return loss

class CoarseNetwork(nn.Module):
    # 论文中的粗网络：5层卷积 + 2层全连接
    # 作用：感知全局场景结构，预测大致的深度图轮廓
    # 输入：3×228×304 (RGB图像)
    # 输出：1×55×74 (深度图)
    def __init__(self):
        super(CoarseNetwork,self).__init__()
        # ----- 特征提取层：5个卷积块 -----
        # Sequential: 按顺序执行里面的层
        self.features=nn.Sequential(
            # ===== 卷积块1 =====
            # Conv2d: 2D卷积层
            #   输入通道数: 3 (RGB三通道)
            #   输出通道数: 96 (特征图数量)
            #   kernel_size=11: 卷积核大小11×11，大核捕捉大范围特征
            #   stride=4: 步长4，大幅降低分辨率，减少计算量
            nn.Conv2d(3,96,kernel_size=11,stride=4),
             # ReLU: 激活函数，引入非线性，负值变为0，正值不变
            # inplace=True: 原地操作，节省内存
            nn.ReLU(inplace=True),
            # MaxPool2d: 最大池化，取2×2区域的最大值
            # kernel_size=2, stride=2: 尺寸减半
            nn.MaxPool2d(kernel_size=2,stride=2),

             # ===== 卷积块2 =====
            # 输入96通道，输出256通道
            # padding=2: 在图像周围补2圈0，使输出尺寸不变
            nn.Conv2d(96,256,kernel_size=5,padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2,stride=2),

            # ===== 卷积块3 =====
            # 256 → 384通道，没有池化层
            nn.Conv2d(256,384,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),

            # ===== 卷积块4 =====
            # 384 → 384通道，保持通道数不变
            nn.Conv2d(384,384,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),
   
            # ===== 卷积块5 =====
            # 384 → 256通道
            nn.Conv2d(384,256,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),
        )

         # ----- 回归层：2个全连接层 -----
        # 将卷积提取的特征图转换为深度值
        self.regressor=nn.Sequential(
            # Flatten: 展平操作，将2D特征图变成1D向量
            # 输入特征图: [batch, 256, 13, 18]
            # 展平后: [batch, 256×13×18 = 59904]
            nn.Flatten(),

             # ----- 第1个全连接层 -----
            # Linear: 线性变换 y = xW^T + b
            #   in_features=59904: 输入维度
            #   out_features=4096: 输出维度（AlexNet的标准尺寸）
            nn.Linear(59904, 4096),  # 59904 是正确维度
            nn.ReLU(inplace=True),

            # Dropout: 随机失活，防止过拟合
            # p=0.5: 50%的神经元随机置0，每次训练都不同
            nn.Dropout(0.5),

             # ----- 第2个全连接层 -----
            # 输入4096，输出4070 (= 74×55)
            # 输出深度图的所有像素值（展平形式）
            nn.Linear(4096, 74 * 55),

             # Sigmoid: 将输出压缩到(0,1)区间
            # 公式: sigmoid(x) = 1/(1+e^(-x))
            # 作用: 避免pred为负数，防止log计算时出现nan
            nn.Sigmoid(),  #用来避免pred=负数的情况 从而导致 梯度爆炸，loss=nan
        )

    def forward(self,x):
        #前向传播：输入图像 → 输出深度图
        
        # 参数:
        #     x: 输入图像，形状 [batch, 3, 228, 304]
        
        # 返回:
        #     深度图，形状 [batch, 1, 55, 74]

         # 步骤1: 通过5层卷积提取特征
        # 输入: [batch, 3, 228, 304]
        # 输出: [batch, 256, 13, 18]
        x=self.features(x)

        # 步骤2: 通过全连接层回归深度值
        # 输入: [batch, 256, 13, 18] → 展平为 [batch, 59904]
        # 输出: [batch, 4070]
        x=self.regressor(x)

        # 步骤3: 重塑为深度图格式
        # view: 改变张量形状，不改变数据
        #   -1: 自动推断batch大小
        #   1: 1个通道（深度图是单通道）
        #   55: 深度图高度
        #   74: 深度图宽度
        x=x.view(-1,1,55,74)
        return x

# ============================================================
# 第4部分：细尺度网络（Fine-scale Network）
# ============================================================
class FineNetwork(nn.Module):
    # 论文中的细网络：全卷积结构，无全连接层
    # 作用：在粗预测的基础上进行局部精细化，增加边缘细节
    # 输入：原始图像(3×228×304) + 粗网络深度图(1×55×74)
    # 输出：精修后的深度图(1×55×74)
    def __init__(self):
        super(FineNetwork,self).__init__()
        # ----- 第1层：提取图像局部特征 -----
        # 这是一个浅层卷积网络，保持较原始的空间信息
        self.conv1=nn.Sequential(
            # Conv2d: 3通道 → 64通道
            # kernel_size=9: 感受野适中
            # stride=2: 步长2，降低分辨率
            # padding=3: 使输出尺寸为输入的一半
            nn.Conv2d(3,64,kernel_size=9,stride=2,padding=3),
            nn.ReLU(inplace=True),
            # MaxPool2d: 尺寸再减半
            # stride=2, padding=0: 标准的池化
            nn.MaxPool2d(kernel_size=2,stride=2, padding=0),
        )
        # ----- 精修层：融合图像特征和粗深度 -----
        # 输入通道: 64(图像特征) + 1(粗深度) = 65
        # 输出通道: 1(精修后的深度)
        self.refine=nn.Sequential(
            # 卷积层1: 65 → 64通道，保持尺寸
            nn.Conv2d(65,64,kernel_size=5,padding=2),
            nn.ReLU(inplace=True),
            # 卷积层2: 64 → 64通道，保持尺寸
            nn.Conv2d(64,64,kernel_size=5,padding=2),
            nn.ReLU(inplace=True),
            # 卷积层3: 64 → 1通道，输出最终深度图
            nn.Conv2d(64,1,kernel_size=5,padding=2),
            nn.Sigmoid(),
        )

    def forward(self,img,coarse_depth):
        # 前向传播：融合图像和粗深度，输出精修深度
        
        # 参数:
        #     img: 原始RGB图像 [batch, 3, 228, 304]
        #     coarse_depth: 粗网络输出的深度图 [batch, 1, 55, 74]
        
        # 返回:
        #     fine_depth: 精修后的深度图 [batch, 1, 55, 74]

         # 步骤1: 提取图像的局部特征
        # 输入: [batch, 3, 228, 304]
        # 输出: [batch, 64, 57, 76]  (经过两次下采样)
        f=self.conv1(img)
        if f.shape[2:] != coarse_depth.shape[2:]:
            f = torch.nn.functional.interpolate(
            f, size=coarse_depth.shape[2:], mode='bilinear', align_corners=False
            )
        #下面是打印调试，我已经注释掉了  打印尺寸用于调试（可以删除）
        # print(f"f shape: {f.shape}, coarse_depth shape: {coarse_depth.shape}")

         # 步骤3: 在通道维度上拼接图像特征和粗深度
        # dim=1: 通道维度
        # 结果: [batch, 65, 55, 74]  需要使用到coarse_depth来与自己细网络输出的图像特征拼接，最后输出精准的图像特征
        concat=torch.cat([f,coarse_depth],dim=1)

         # 步骤4: 通过精修层，输出最终深度图
        fine_depth=self.refine(concat)
        return fine_depth
    
 # ============================================================
# 第5部分：完整深度估计网络
# ===========================================================   
class DepthEstimationNet(nn.Module):
    def __init__(self):
        # """初始化两个子网络"""
        super(DepthEstimationNet,self).__init__()
        # 粗尺度网络：预测全局深度结构
        self.coarse=CoarseNetwork()
        # 细尺度网络：局部精修
        self.fine=FineNetwork()

    def forward(self,x):
        # 前向传播：图像 → 粗深度 → 精修深度
        
        # 参数:
        #     x: 输入图像 [batch, 3, 228, 304]
        
        # 返回:
        #     fine_out: 精修后的深度图 [batch, 1, 55, 74]
        #     coarse_out: 粗网络深度图 [batch, 1, 55, 74]

        # 步骤1: 粗网络预测全局结构
        coarse_out=self.coarse(x)

        # 步骤2: 细网络精修局部细节（同时输入图像和粗深度）
        fine_out=self.fine(x,coarse_out)

         # 返回两个输出（细网络结果用于最终预测，粗网络结果用于可视化）
        return fine_out,coarse_out

    