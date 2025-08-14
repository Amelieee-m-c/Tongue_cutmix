import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式後端
import matplotlib.pyplot as plt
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
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor

def tensor_to_numpy(tensor):
    """將張量轉換為 numpy 數組"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    tensor = denormalize_image(tensor)
    tensor = tensor.permute(1, 2, 0)  # CHW -> HWC
    return tensor.numpy()

def create_cutmix_visualization():
    """創建 CutMix 可視化"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    dataset = TongueDataset("test.csv", "images", label_cols)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    # 獲取數據
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    print(f"原始圖片形狀: {x_whole.shape}")
    print(f"標籤: {labels}")
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
    print(f"CutMix 切割區域: {bbox}")
    
    # 創建可視化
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
    axes[0, 0].set_title('原始全圖', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_body_orig)
    axes[0, 1].set_title('原始舌身', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(img_edge_orig)
    axes[0, 2].set_title('原始舌邊', fontsize=12)
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(img_whole_mixed)
    axes[1, 0].set_title('CutMix 全圖', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_body_mixed)
    axes[1, 1].set_title('CutMix 舌身', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_edge_mixed)
    axes[1, 2].set_title('CutMix 舌邊', fontsize=12)
    axes[1, 2].axis('off')
    
    # 標記切割區域
    bbx1, bby1, bbx2, bby2 = bbox
    for j in range(3):
        rect = plt.Rectangle((bby1, bbx1), bby2-bby1, bbx2-bbx1, 
                           linewidth=3, edgecolor='red', facecolor='none')
        axes[1, j].add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('cutmix_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()  # 關閉圖形以釋放記憶體
    
    print("✅ CutMix 可視化已保存為 'cutmix_visualization.png'")
    print(f"切割區域: {bbox}")
    
    # 顯示標籤信息
    print("\n=== 樣本標籤信息 ===")
    for i in range(2):
        print(f"樣本 {i+1}:")
        for j, col in enumerate(label_cols):
            if labels[i, j] == 1:
                print(f"  - {col}")
        print()

def create_multiple_cutmix_examples():
    """創建多個 CutMix 範例"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    dataset = TongueDataset("test.csv", "images", label_cols)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 獲取數據
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
    # 創建可視化
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    
    for i in range(4):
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
        axes[i, 0].set_title(f'樣本 {i+1} - 原始全圖', fontsize=10)
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(img_whole_mixed)
        axes[i, 1].set_title(f'樣本 {i+1} - CutMix 全圖', fontsize=10)
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(img_body_mixed)
        axes[i, 2].set_title(f'樣本 {i+1} - CutMix 舌身', fontsize=10)
        axes[i, 2].axis('off')
        
        # 標記切割區域
        bbx1, bby1, bbx2, bby2 = bbox
        for j in range(1, 3):  # 只對 CutMix 後的圖片標記
            rect = plt.Rectangle((bby1, bbx1), bby2-bby1, bbx2-bbx1, 
                               linewidth=2, edgecolor='red', facecolor='none')
            axes[i, j].add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('cutmix_multiple_examples.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✅ 多個 CutMix 範例已保存為 'cutmix_multiple_examples.png'")

if __name__ == "__main__":
    print("=== CutMix 數據增強可視化 ===")
    
    # 創建單個對比圖
    print("\n1. 創建 CutMix 對比圖:")
    create_cutmix_visualization()
    
    # 創建多個範例
    print("\n2. 創建多個 CutMix 範例:")
    create_multiple_cutmix_examples()
    
    print("\n✅ 所有可視化圖片已生成完成！")
