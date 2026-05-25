import torch
import os
import urllib.request
import ssl
from tqdm import tqdm
from config import Config

ssl._create_default_https_context=ssl._create_unverified_context

def download_file(url,dest_depth):
    if os.path.exists(dest_depth):
        print(f"文件已存在: {dest_path}")
        return
    
    os.makedirs(os.path.dirname(dest_depth),exist_ok=True)
    print(f"下载: {url} -> {dest_path}")

    class DownloadProgressBar(tqdm):
        def update(self, b = 1,bsize=1,tsize=None):
           if tsize is not None:
               self.total=tsize
               self.update(b*bsize-self.n)
           
    try: #这里没看懂
        with DownloadProgressBar(unit='B',unit_scale=True,miniters=1,desc=os.path.basename(dest_depth)) as t:
            urllib.request.urlretrieve(url,dest_depth,reporthook=t.update_to)

#上面也没看懂        
    except Exception as e:
        print(f"下载失败: {e}")
    
    if __name__ =="mian":
        cfg=Config()
        raw_dir=os.path.join(cfg,DATA_PATH,'raw')
        os.makedirs(raw_dir,exist_ok=True)

    data_url = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
    splits_url = "https://github.com/ankurhanda/nyuv2-meta-data/raw/master/splits.mat"

    print("开始下载 NYU Depth V2 相关文件...")
    print("注意: 主数据集 nyu_depth_v2_labeled.mat 体积约 4.5GB，可能需要较长时间")

    download_file(data_url, os.path.join(raw_dir, 'nyu_depth_v2_labeled.mat'))
    download_file(splits_url, os.path.join(raw_dir, 'splits.mat'))
    ##上面这里应该就是要下载数据集了，请注意我的虚拟机硬盘没有分配太多，所以这里我建议下载到share文件夹中，
    ##用物理机的空间来帮我增加虚拟机空间

    print("下载流程结束。请确保 nyu_depth_v2_labeled.mat 文件完整下载。")