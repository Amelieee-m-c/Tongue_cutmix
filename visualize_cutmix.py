import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image
import cv2
import os

def rand_bbox(size, lam):
    """生成隨機的切割區域"""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def cutmix_three_branches(x_whole, x_body, x_edge, alpha=1.0):
    """對三分支進行 CutMix"""
    batch_size = x_whole.size(0)
    indices = torch.randperm(batch_size)
    
    lam = np.random.beta(alpha, alpha)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x_whole.size(), lam)
    
    x_whole_mixed = x_whole.clone()
    x_body_mixed = x_body.clone()
    x_edge_mixed = x_edge.clone()
    
    x_whole_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_whole[indices, :, bbx1:bbx2, bby1:bby2]
    x_body_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_body[indices, :, bbx1:bbx2, bby1:bby2]
    x_edge_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_edge[indices, :, bbx1:bbx2, bby1:bby2]
    
    return x_whole_mixed, x_body_mixed, x_edge_mixed, (bbx1, bby1, bbx2, bby2)

def denormalize_image(tensor):
    """將標準化的張量轉換回原始圖像格式"""
    # 反標準化: (x - mean) / std -> x
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor

def tensor_to_numpy(tensor):
    """將張量轉換為 numpy 數組"""
    if tensor.dim() == 4:
        tensor = tensor[0]  # 取第一個樣本
    tensor = denormalize_image(tensor)
    tensor = tensor.permute(1, 2, 0)  # CHW -> HWC
    return tensor.numpy()

def visualize_cutmix_effect(test_csv, image_root, num_samples=3):
    """可視化 CutMix 效果"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TongueDataset(test_csv, image_root, label_cols)
    loader = DataLoader(dataset, batch_size=num_samples, shuffle=True)

    # 獲取一個 batch 的數據
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    print(f"原始圖片形狀: {x_whole.shape}")
    print(f"標籤: {labels}")
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
    print(f"CutMix 切割區域: {bbox}")
    
    # 創建可視化
    fig, axes = plt.subplots(num_samples, 6, figsize=(20, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # 原始圖片
        img_whole = tensor_to_numpy(x_whole[i])
        img_body = tensor_to_numpy(x_body[i])
        img_edge = tensor_to_numpy(x_edge[i])
        
        # CutMix 後的圖片
        img_whole_mixed = tensor_to_numpy(x_whole_mixed[i])
        img_body_mixed = tensor_to_numpy(x_body_mixed[i])
        img_edge_mixed = tensor_to_numpy(x_edge_mixed[i])
        
        # 顯示圖片
        axes[i, 0].imshow(img_whole)
        axes[i, 0].set_title(f'原始全圖 (樣本 {i+1})')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(img_body)
        axes[i, 1].set_title(f'原始舌身 (樣本 {i+1})')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(img_edge)
        axes[i, 2].set_title(f'原始舌邊 (樣本 {i+1})')
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(img_whole_mixed)
        axes[i, 3].set_title(f'CutMix 全圖 (樣本 {i+1})')
        axes[i, 3].axis('off')
        
        axes[i, 4].imshow(img_body_mixed)
        axes[i, 4].set_title(f'CutMix 舌身 (樣本 {i+1})')
        axes[i, 4].axis('off')
        
        axes[i, 5].imshow(img_edge_mixed)
        axes[i, 5].set_title(f'CutMix 舌邊 (樣本 {i+1})')
        axes[i, 5].axis('off')
        
        # 在 CutMix 圖片上標記切割區域
        bbx1, bby1, bbx2, bby2 = bbox
        for j in range(3, 6):  # 只對 CutMix 後的圖片標記
            rect = plt.Rectangle((bby1, bbx1), bby2-bby1, bbx2-bbx1, 
                               linewidth=2, edgecolor='red', facecolor='none')
            axes[i, j].add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('cutmix_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ CutMix 可視化已保存為 'cutmix_visualization.png'")
    
    # 顯示標籤信息
    print("\n=== 樣本標籤信息 ===")
    for i in range(num_samples):
        print(f"樣本 {i+1}:")
        for j, col in enumerate(label_cols):
            if labels[i, j] == 1:
                print(f"  - {col}")
        print()

def visualize_single_cutmix_comparison(test_csv, image_root):
    """可視化單個樣本的 CutMix 對比"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TongueDataset(test_csv, image_root, label_cols)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    # 獲取兩個樣本
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
    # 創建對比圖
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 原始樣本
    img_whole_orig = tensor_to_numpy(x_whole[0])
    img_body_orig = tensor_to_numpy(x_body[0])
    img_edge_orig = tensor_to_numpy(x_edge[0])
    
    # CutMix 後的樣本
    img_whole_mixed = tensor_to_numpy(x_whole_mixed[0])
    img_body_mixed = tensor_to_numpy(x_body_mixed[0])
    img_edge_mixed = tensor_to_numpy(x_edge_mixed[0])
    
    # 顯示對比
    axes[0, 0].imshow(img_whole_orig)
    axes[0, 0].set_title('原始全圖')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_body_orig)
    axes[0, 1].set_title('原始舌身')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(img_edge_orig)
    axes[0, 2].set_title('原始舌邊')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(img_whole_mixed)
    axes[1, 0].set_title('CutMix 全圖')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_body_mixed)
    axes[1, 1].set_title('CutMix 舌身')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_edge_mixed)
    axes[1, 2].set_title('CutMix 舌邊')
    axes[1, 2].axis('off')
    
    # 標記切割區域
    bbx1, bby1, bbx2, bby2 = bbox
    for j in range(3):
        rect = plt.Rectangle((bby1, bbx1), bby2-bby1, bbx2-bbx1, 
                           linewidth=3, edgecolor='red', facecolor='none')
        axes[1, j].add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('cutmix_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ CutMix 對比圖已保存為 'cutmix_comparison.png'")
    print(f"切割區域: {bbox}")

if __name__ == "__main__":
    print("=== CutMix 數據增強可視化 ===")
    
    # 可視化多個樣本
    print("\n1. 多樣本 CutMix 效果:")
    visualize_cutmix_effect("test.csv", "images", num_samples=3)
    
    # 可視化單個樣本對比
    print("\n2. 單樣本 CutMix 對比:")
    visualize_single_cutmix_comparison("test.csv", "images")
