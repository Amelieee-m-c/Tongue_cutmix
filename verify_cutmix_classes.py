import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
    
    return x_whole_mixed, x_body_mixed, x_edge_mixed, (bbx1, bby1, bbx2, bby2), indices

def denormalize_image(tensor):
    """將標準化的張量轉換回原始圖像格式"""
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor

def tensor_to_pil(tensor):
    """將張量轉換為 PIL 圖像"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    tensor = denormalize_image(tensor)
    tensor = tensor.permute(1, 2, 0)  # CHW -> HWC
    tensor = (tensor * 255).byte().numpy()
    return Image.fromarray(tensor)

def draw_bbox_on_image(image, bbox, color='red', width=3):
    """在圖像上繪製邊界框"""
    draw = ImageDraw.Draw(image)
    bbx1, bby1, bbx2, bby2 = bbox
    draw.rectangle([bby1, bbx1, bby2, bbx2], outline=color, width=width)
    return image

def get_class_names(labels, label_cols):
    """獲取樣本的類別名稱"""
    class_names = []
    for i, label in enumerate(labels):
        if label == 1:
            class_names.append(label_cols[i])
    return class_names if class_names else ['無特徵']

def verify_cutmix_mixing():
    """驗證 CutMix 是否真的在混合不同類別的樣本"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    dataset = TongueDataset("test.csv", "images", label_cols)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 獲取數據
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    print("=== 原始樣本類別分析 ===")
    for i in range(4):
        class_names = get_class_names(labels[i], label_cols)
        print(f"樣本 {i+1}: {', '.join(class_names)}")
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox, indices = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
    print(f"\n=== CutMix 混合分析 ===")
    print(f"切割區域: {bbox}")
    print(f"混合索引: {indices}")
    
    # 分析混合情況
    print("\n=== 混合詳細分析 ===")
    for i in range(4):
        original_classes = get_class_names(labels[i], label_cols)
        mixed_classes = get_class_names(labels[indices[i]], label_cols)
        print(f"樣本 {i+1} 原始類別: {', '.join(original_classes)}")
        print(f"樣本 {i+1} 混合來源: 樣本 {indices[i]+1} ({', '.join(mixed_classes)})")
        
        # 檢查是否真的混合了不同類別
        if original_classes != mixed_classes:
            print(f"  ✅ 不同類別混合!")
        else:
            print(f"  ⚠️  相同類別混合")
        print()
    
    # 創建可視化
    create_mixing_visualization(x_whole, x_whole_mixed, labels, indices, bbox, label_cols)
    
    return labels, indices

def create_mixing_visualization(x_whole, x_whole_mixed, labels, indices, bbox, label_cols):
    """創建混合可視化"""
    # 轉換為 PIL 圖像
    img_orig = tensor_to_pil(x_whole[0])
    img_mixed = tensor_to_pil(x_whole_mixed[0])
    
    # 在 CutMix 圖片上繪製邊界框
    img_mixed = draw_bbox_on_image(img_mixed, bbox, color='red', width=5)
    
    # 創建對比圖
    img_width, img_height = img_orig.size
    combined_image = Image.new('RGB', (img_width * 2, img_height), 'white')
    
    combined_image.paste(img_orig, (0, 0))
    combined_image.paste(img_mixed, (img_width, 0))
    
    # 添加標題和類別信息
    draw = ImageDraw.Draw(combined_image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    # 原始圖片標題
    original_classes = get_class_names(labels[0], label_cols)
    draw.text((10, 10), f"原始圖片: {', '.join(original_classes)}", fill='white', font=font)
    
    # CutMix 圖片標題
    mixed_classes = get_class_names(labels[indices[0]], label_cols)
    draw.text((img_width + 10, 10), f"CutMix 後 (來自樣本{indices[0]+1}): {', '.join(mixed_classes)}", fill='white', font=font)
    
    # 添加混合說明
    if original_classes != mixed_classes:
        draw.text((10, img_height - 40), "✅ 不同類別混合", fill='green', font=small_font)
    else:
        draw.text((10, img_height - 40), "⚠️ 相同類別混合", fill='orange', font=small_font)
    
    # 保存圖像
    combined_image.save('cutmix_mixing_verification.png', 'PNG')
    
    print("✅ 混合驗證圖已保存為 'cutmix_mixing_verification.png'")

def analyze_multiple_batches():
    """分析多個 batch 的混合情況"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    dataset = TongueDataset("test.csv", "images", label_cols)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    total_mixes = 0
    different_class_mixes = 0
    
    print("=== 分析多個 Batch 的混合情況 ===")
    
    for batch_idx in range(5):  # 分析5個batch
        (x_whole, x_body, x_edge), labels = next(iter(loader))
        
        # 應用 CutMix
        x_whole_mixed, x_body_mixed, x_edge_mixed, bbox, indices = cutmix_three_branches(
            x_whole, x_body, x_edge, alpha=1.0
        )
        
        print(f"\nBatch {batch_idx + 1}:")
        for i in range(4):
            original_classes = get_class_names(labels[i], label_cols)
            mixed_classes = get_class_names(labels[indices[i]], label_cols)
            
            total_mixes += 1
            if original_classes != mixed_classes:
                different_class_mixes += 1
                print(f"  樣本 {i+1}: ✅ 不同類別混合 ({', '.join(original_classes)} -> {', '.join(mixed_classes)})")
            else:
                print(f"  樣本 {i+1}: ⚠️ 相同類別混合 ({', '.join(original_classes)})")
    
    print(f"\n=== 統計結果 ===")
    print(f"總混合次數: {total_mixes}")
    print(f"不同類別混合: {different_class_mixes}")
    print(f"相同類別混合: {total_mixes - different_class_mixes}")
    print(f"不同類別混合比例: {different_class_mixes/total_mixes*100:.1f}%")

if __name__ == "__main__":
    print("=== CutMix 類別混合驗證 ===")
    
    # 驗證單個 batch
    print("\n1. 驗證單個 Batch 的混合情況:")
    verify_cutmix_mixing()
    
    # 分析多個 batch
    print("\n2. 分析多個 Batch 的混合情況:")
    analyze_multiple_batches()
    
    print("\n✅ 驗證完成！")
