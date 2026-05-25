import torch
import torch.optim as optim
import os
from tqdm import tqdm 
import sys
sys.path.append('.')

from config import Config
from models.depth_net import DepthEstimationNet,ScaleInvariantLoss
from data.dataset import get_loaders

def train_coarse (model,loader,criterion,optimizer,device):
    model.train()
    total_loss=0
    pbar =tqdm(loader,desc="Coarse Training")

    for i, (img, depth) in enumerate(pbar):
        img,depth=img.to(device),depth.to(device)

        #if i == 0:
        #    print(f"img shape: {img.shape}")
        #    print(f"depth shape: {depth.shape}")
        #    print(f"depth min: {depth.min()}, max: {depth.max()}")

        optimizer.zero_grad()
        _,coarse_out=model(img)
        
        # if coarse_out.shape != depth.shape:
        #    print(f"Shape mismatch - coarse_out: {coarse_out.shape}, depth: {depth.shape}")
        #    depth = torch.nn.functional.interpolate(
        #    depth, size=coarse_out.shape[2:], mode='bilinear', align_corners=False
        #    )

        loss =criterion(coarse_out,depth)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()
        pbar.set_postfix({'loss':loss.item()})

    return total_loss/len(loader)

def train_fine(model,loader,criterion,optimizer,device):
    model.train()
    total_loss=0
    pbar=tqdm(loader,desc="Fine Training")
    for img,depth in pbar:
        img,depth=img.to(device),depth.to(device)

        optimizer.zero_grad()
        fine_out,_=model(img)
        loss=criterion(fine_out,depth)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()
        pbar.set_postfix({'loss':loss.item()})

    return total_loss/len(loader)

def validate(model,loader,criterion,device):
    model.eval()
    total_loss=0
    with torch.no_grad():
        for img,depth in loader:
            img,depth=img.to(device),depth.to(device)
            fine_out,_=model(img)
            loss=criterion(fine_out,depth)
            total_loss +=loss.item()
    return total_loss/len(loader)

def main():
    cfg=Config()
    device=torch.device(cfg.DEVICE)
    print(f"使用设备: {device}")

    train_loader,test_loader=get_loaders(cfg)

    model=DepthEstimationNet().to(device)
    criterion=ScaleInvariantLoss(lambda_param=cfg.LAMBDA)

    os.makedirs(cfg.CKPT_DIR,exist_ok=True)

    print("\n=== 阶段 1/2: 训练粗尺度网络 ===")

    optimizer_coarse=optim.SGD(model.coarse.parameters(),lr=cfg.COARSE_LR,momentum=0.9)

    for epoch in range(cfg.COARSE_EPOCHS):
        loss=train_coarse(model,train_loader,criterion,optimizer_coarse,device)
        val_loss=validate(model,test_loader,criterion,device)

        print(f"Epoch{epoch+1}/{cfg.COARSE_EPOCHS}|Train Loss: {loss:.4f}|Val Loss: {val_loss:.4f}")

        torch.save(model.coarse.state_dict(),os.path.join(cfg.CKPT_DIR,f"coarse_epoch_{epoch+1}.pth")) 

    for param in model.coarse.parameters():
        param.requires_grad=False
        model.coarse.eval()

        # 临时使用MSE损失
    print("\n=== 阶段 2/2: 训练精细化网络 (使用MSE) ===")

# # 用MSE替代尺度不变损失
#     criterion = torch.nn.MSELoss()  # 临时替换

#     optimizer_fine = optim.SGD(model.fine.parameters(), lr=0.0001, momentum=0.9)

#     for epoch in range(5):  # 先试5个epoch
#         loss = train_fine(model, train_loader, criterion, optimizer_fine, device)
#         val_loss = validate(model, test_loader, criterion, device)
#         print(f"Epoch {epoch+1}/5 | Train Loss: {loss:.6f} | Val Loss: {val_loss:.6f}")

    print("\n=== 阶段 2/2: 训练精细化网络 ===")
    optimizer_fine=optim.SGD(model.fine.parameters(),lr=cfg.FINE_LR,momentum=0.9)

    for epoch in range(cfg.FINE_EPOCHS):
        loss=train_fine(model,train_loader,criterion,optimizer_fine,device)
        val_loss=validate(model,test_loader,criterion,device)
        print(f"Epoch{epoch+1}/{cfg.FINE_EPOCHS}|Train Loss:{loss:.4f}|Val Loss:{loss:.4f}")

        torch.save(model.state_dict(),os.path.join(cfg.CKPT_DIR,f"full_model_epoch_{epoch+1}.pth"))

        for param in model.coarse.parameters():
            param.requires_grad=False
        model.coarse.eval()

    print("训练完成！")

if __name__ == "__main__":
    main()
