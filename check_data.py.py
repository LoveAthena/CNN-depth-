import h5py
from config import Config

cfg = Config()
data_path = cfg.DATA_PATH + '/raw/nyu_depth_v2_labeled.mat'

print("打开文件...")
f = h5py.File(data_path, 'r')

print("\n顶层键:")
for key in f.keys():
    print(f"  - {key}")

# 递归打印所有数据集
print("\n所有数据集路径:")
def print_all(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"  {name}: {obj.shape}")

f.visititems(print_all)

f.close()