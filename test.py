import torch
import numpy as np
import sys
from tqdm import tqdm
sys.path.append('.')

from config import Config
from models.depth_net import DepthEstimationNet
from data.dataset import get_loaders

def compute_metrics(pred,target):

    mask=target>0
    pred=pred[mask]
    target=target[mask]

    scale=torch.median(target)/torch.median(pred)
    pred_aligned=pred*scale

    thresh=torch.max((target/pred_aligned),(pred_aligned)/target)
    delta1=(thresh<1.25).float().mean()
    delta2=(thresh<1.25**2).float().mean()
    delta3=(thresh<1.25**3).float().mean()

    abs_rel=torch.mean(torch.abs(pred_aligned-target)/target)
    sq_rel=torch.mean(((pred_aligned-target)**2)/target)

    rmse=torch.sqrt(torch.mean((pred_aligned-target)**2))

    return{
        'abs_rel':abs_rel.item(),
        'sq_rel':sq_rel.item(),
        'rmse':rmse.item(),
        'delta1':delta1.item(),
        'delta2':delta2.item(),
        'delta3':delta3.item(),
    }

def main():
    cfg=Config()
    device=torch.device(cfg.DEVICE)

    _,test_loader=get_loaders(cfg)

    model=DepthEstimationNet().to(device)
    checkpoint=torch.load('./checkpoints/full_model_epoch_15.pth',map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    metrics_list=[]

    with torch.no_grad():
        for img,depth in tqdm(test_loader,desc="Testing"):
            img,depth=img.to(device),depth.to(device)
            fine_out,_=model(img)

            metrics=compute_metrics(fine_out,depth)
            metrics_list.append(metrics)

            avg_metrics={k:np.mean([m[k] for m in metrics_list])for k in metrics_list[0].keys()}

            print("\n========== 测试结果 (NYU Depth V2) ==========")
            print(f"Abs Rel: {avg_metrics['abs_rel']:.4f}")
            print(f"Sq Rel:  {avg_metrics['sq_rel']:.4f}")
            print(f"RMSE:{avg_metrics['rsme']:.4f}")
            print(f"Delta<1.25: {avg_metrics['delta1']:.4f}")
            print(f"Delta<1.25^2: {avg_metrics['delta2']:.4f}")
            print(f"Delta<1.25^3: {avg_metrics['delat3']:.4f}")
            print("===========================================")
            
if __name__ == "__main__":
    main()
