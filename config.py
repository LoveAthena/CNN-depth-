import torch

class Config:
    # ========== 图像尺寸配置 ==========
    ORIGINAL_IMAGE_HEIGHT=228   # 输入图像高度（像素）
    ORIGINAL_IMAGE_WIDTH=304   # 输入图像宽度（像素）
    # 为什么是228x304？论文中统一将NYU图像缩放到这个尺寸
    # 原图是640x480，缩放后计算量更小


     # ========== 深度图输出尺寸 ==========
    COARSE_OUTPUT_HEIGHT=74  # 粗网络输出的深度图高度
    COARSE_OUTPUT_WIDTH=55  # 粗网络输出的深度图宽度
    # 为什么是74x55？大约是输入尺寸的1/4，减少计算量


    # ========== 数据路径 ==========
    DATA_PATH='/mnt/share/NYU_v2_dataset/data/'
    # 数据集存放位置（你放在共享文件夹中）

    # 数据集划分文件的下载链接
    SPLITS_URL='https://github.com/ankurhanda/nyuv2-meta-data/raw/master/splits.mat'
    # 这个文件定义了哪些图片用于训练(795张)，哪些用于测试(654张)

     # ========== 训练超参数 ==========
    # Batch Size：每次训练同时处理2张图片
    # 值越大越稳定但越吃显存，2适合CPU训练或小显存GPU
    BATCH_SIZE=2

    # 数据加载线程数：4个线程并行加载数据
    # 可以提高数据读取速度，但会增加CPU和内存开销
    NUM_WORKERS=4

    # 计算设备：如果CUDA(GPU)可用则用GPU，否则用CPU
    # 你的设备显示为cpu，说明没有检测到GPU
    DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

    # ========== 训练阶段参数 ==========
    # 粗网络学习率：0.001 = 0.1%
    # 学习率决定了每次参数更新的步长，太大易震荡，太小收敛慢
    COARSE_LR=0.001

    # 粗网络训练轮数：整个数据集训练15遍
    # 每个epoch有795张图片 ÷ 2(Batch Size) = 398个迭代步数
    COARSE_EPOCHS=15

    # ========== 细网络参数（需要添加）==========
    FINE_LR = 0.001        # 细网络学习率
    FINE_EPOCHS = 15       # 细网络训练轮数

    # ========== 损失函数参数 ==========
    # 尺度不变损失函数的λ参数，论文建议值为0.5
    # λ控制全局尺度偏差的惩罚强度
    LAMBDA=0.5

    # ========== 模型保存配置 ==========
    # 模型检查点保存目录（保存在共享文件夹，避免系统盘空间不足）
    # 训练好的模型会保存为: /mnt/share/NYU_v2_dataset/checkpoint/coarse_epoch_1.pth
    CKPT_DIR='/mnt/share/NYU_v2_dataset/checkpoint/'

    # 是否使用预训练权重：True表示使用ImageNet预训练的特征提取层
    # 可以加快收敛速度，提高精度
    COARSE_PRETRAINED=True
