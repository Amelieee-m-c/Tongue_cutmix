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
    
    return x_whole_mixed, x_body_mixed, x_edge_mixed, (bbx1, bby1, bbx2, bby2)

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
    
    # 轉換為 PIL 圖像
    img_whole_orig = tensor_to_pil(x_whole[0])
    img_body_orig = tensor_to_pil(x_body[0])
    img_edge_orig = tensor_to_pil(x_edge[0])
    
    img_whole_mixed = tensor_to_pil(x_whole_mixed[0])
    img_body_mixed = tensor_to_pil(x_body_mixed[0])
    img_edge_mixed = tensor_to_pil(x_edge_mixed[0])
    
    # 在 CutMix 圖片上繪製邊界框
    img_whole_mixed = draw_bbox_on_image(img_whole_mixed, bbox)
    img_body_mixed = draw_bbox_on_image(img_body_mixed, bbox)
    img_edge_mixed = draw_bbox_on_image(img_edge_mixed, bbox)
    
    # 創建組合圖像
    # 計算組合圖像的尺寸
    img_width, img_height = img_whole_orig.size
    combined_width = img_width * 3
    combined_height = img_height * 2
    
    # 創建空白圖像
    combined_image = Image.new('RGB', (combined_width, combined_height), 'white')
    
    # 放置原始圖片
    combined_image.paste(img_whole_orig, (0, 0))
    combined_image.paste(img_body_orig, (img_width, 0))
    combined_image.paste(img_edge_orig, (img_width * 2, 0))
    
    # 放置 CutMix 圖片
    combined_image.paste(img_whole_mixed, (0, img_height))
    combined_image.paste(img_body_mixed, (img_width, img_height))
    combined_image.paste(img_edge_mixed, (img_width * 2, img_height))
    
    # 添加標題文字
    draw = ImageDraw.Draw(combined_image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # 添加標題
    titles = ['原始全圖', '原始舌身', '原始舌邊', 
              'CutMix 全圖', 'CutMix 舌身', 'CutMix 舌邊']
    positions = [(0, 0), (img_width, 0), (img_width * 2, 0),
                 (0, img_height), (img_width, img_height), (img_width * 2, img_height)]
    
    for title, pos in zip(titles, positions):
        draw.text((pos[0] + 10, pos[1] + 10), title, fill='white', font=font)
        # 添加黑色背景
        bbox = draw.textbbox((pos[0] + 10, pos[1] + 10), title, font=font)
        draw.rectangle(bbox, fill='black')
        draw.text((pos[0] + 10, pos[1] + 10), title, fill='white', font=font)
    
    # 保存圖像
    combined_image.save('cutmix_visualization.png', 'PNG')
    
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

def create_simple_cutmix_example():
    """創建簡單的 CutMix 範例"""
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    dataset = TongueDataset("test.csv", "images", label_cols)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    # 獲取數據
    (x_whole, x_body, x_edge), labels = next(iter(loader))
    
    # 應用 CutMix
    x_whole_mixed, x_body_mixed, x_edge_mixed, bbox = cutmix_three_branches(
        x_whole, x_body, x_edge, alpha=1.0
    )
    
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
    
    # 添加標題
    draw = ImageDraw.Draw(combined_image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    draw.text((10, 10), "原始圖片", fill='white', font=font)
    draw.text((img_width + 10, 10), "CutMix 後", fill='white', font=font)
    
    # 保存圖像
    combined_image.save('cutmix_simple_example.png', 'PNG')
    
    print("✅ 簡單 CutMix 範例已保存為 'cutmix_simple_example.png'")
    print(f"切割區域: {bbox}")

if __name__ == "__main__":
    print("=== CutMix 數據增強可視化 ===")
    
    # 創建詳細可視化
    print("\n1. 創建詳細 CutMix 可視化:")
    create_cutmix_visualization()
    
    # 創建簡單範例
    print("\n2. 創建簡單 CutMix 範例:")
    create_simple_cutmix_example()
    
    print("\n✅ 所有可視化圖片已生成完成！")
