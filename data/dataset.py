import os    # 操作系统接口，用于文件路径操作
import torch # PyTorch主库
import numpy as np  # 数值计算库，处理数组
from torch.utils.data import Dataset, DataLoader  # PyTorch数据加载工具
from torchvision import transforms # 图像预处理工具 
import h5py  # 读取.mat文件（Matlab格式）
import scipy.io as sio  # 读取.mat文件的另一种方式
from PIL import Image   # Python图像处理库
import random   # 随机数生成，用于数据增强
from scipy.ndimage import zoom  # 图像缩放（用于深度图）

class NYUDepthDataset(Dataset):
    def __init__(self,config,split='train',transform=None):
        self.config=config
        self.split=split
        self.transform=transform

        data_path=os.path.join(config.DATA_PATH,'raw/nyu_depth_v2_labeled.mat')
        split_path=os.path.join(config.DATA_PATH,'raw/splits.mat')

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"请将数据集放在 {data_path}")
        
        print(f"加载 NYU Depth V2 数据...")


        self.data=h5py.File(data_path,'r')
        self.splits=sio.loadmat(split_path)

        self.images=np.array(self.data['images']).transpose(3,2,0,1)
        self.depths=np.array(self.data['depths']).transpose(2,0,1)

        if split=="train":
            self.indices=self.splits['trainNdxs'].flatten() -1
        else:
            self.indices=self.splits['testNdxs'].flatten() -1
        
        print(f"{split} 集数量: {len(self.indices)}")

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx=self.indices[idx]

        img = np.array(self.data['images'][real_idx]).astype(np.float32) / 255.0
        if len(img.shape) == 3 and img.shape[0] == 3:
            img = img.transpose(1, 2, 0)  # (3, 640, 480) -> (640, 480, 3)

        # 转换维度: (640, 480, 3) -> (3, 640, 480) 用于PIL
        #img = img.transpose(2, 0, 1)

        depth = np.array(self.data['depths'][real_idx]).astype(np.float32)

        img_pil = Image.fromarray((img * 255).astype(np.uint8)) 

        target_size=(self.config.ORIGINAL_IMAGE_WIDTH,self.config.ORIGINAL_IMAGE_HEIGHT)
        img_resized=img_pil.resize(target_size,Image.BILINEAR)

        zoom_factors=(self.config.ORIGINAL_IMAGE_HEIGHT/640,self.config.ORIGINAL_IMAGE_WIDTH/480)


        depth_resized=zoom(depth,zoom_factors,order=1)

        output_size = (self.config.COARSE_OUTPUT_HEIGHT, self.config.COARSE_OUTPUT_WIDTH)

        zoom_factors_out=(output_size[1]/self.config.ORIGINAL_IMAGE_HEIGHT,
                          output_size[0]/self.config.ORIGINAL_IMAGE_WIDTH)
        depth_target=zoom(depth_resized,zoom_factors_out,order=1)

        depth_target=np.clip(depth_target,0,10)/10.0

        img_tensor=transforms.ToTensor()(img_resized)#这是个什么写法？
        depth_tensor=torch.from_numpy(depth_target).unsqueeze(0).float()

        #if self.split=='train' and self.transform:  #这又是个什么写法
            #img_tensor,depth_tensor=self.transform(img_tensor,depth_tensor)

        if self.split == 'train' and self.transform is not None:
            img_tensor, depth_tensor = self.transform(img_tensor, depth_tensor)

        return img_tensor,depth_tensor
class JoinTransform:
    def __init__(self,config):
        self.config=config

    def __call__(self, img, depth):
        if random.random()>0.5:
            img=transforms.functional.hflip(img)
            depth=transforms.functional.hflip(depth)

        scale=random.uniform(1.0,1.5)
        h,w=img.shape[1],img.shape[2]
        new_h,new_w=int(h*scale),int(w*scale)
        img=transforms.functional.resize(img,(new_h,new_w))
        depth = transforms.functional.resize(depth, (new_h, new_w))

        i,j,h,w=transforms.RandomCrop.get_params(img,output_size=(self.config.ORIGINAL_IMAGE_HEIGHT,
                                                                  self.config.ORIGINAL_IMAGE_WIDTH))
        img=transforms.functional.crop(img,i,j,h,w)
        depth=transforms.functional.crop(depth,i,j,h,w)

        img=transforms.ColorJitter(brightness=0.2,contrast=0.2,saturation=0.2)(img)#和上面一样什么情况。
        
def get_loaders(config):
     # 暂时禁用数据增强，先让训练跑起来

    transform_train = None  # 改为 None
    
    #transform_train=JoinTransform(config)

    transform_test=None

    train_dataset=NYUDepthDataset(config,split='train',transform=transform_train)
    test_dataset=NYUDepthDataset(config,split='test',transform=transform_test)

    train_loader=DataLoader(train_dataset,batch_size=config.BATCH_SIZE,shuffle=True,
                                num_workers=0,pin_memory=True)
    test_loader=DataLoader(test_dataset,batch_size=config.BATCH_SIZE,shuffle=False,
                                num_workers=0,pin_memory=True)
        
    return train_loader,test_loader


