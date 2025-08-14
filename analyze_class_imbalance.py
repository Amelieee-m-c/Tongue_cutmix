import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pandas as pd

def analyze_model_predictions(test_csv, image_root, model_path="swin_best_fold1.pth"):
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TongueDataset(test_csv, image_root, label_cols)
    loader = DataLoader(dataset, batch_size=8)

    model = SwinClassifierWithBranches(num_classes=len(label_cols))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for (x_whole, x_body, x_edge), labels in loader:
            x_whole = x_whole.to(device)
            x_body = x_body.to(device)
            x_edge = x_edge.to(device)
            outputs = model(x_whole, x_body, x_edge)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_preds.append(preds)
            all_labels.append(labels.numpy())
            all_probs.append(probs)

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)

    print("=== 數據分布分析 ===")
    print("測試集總樣本數:", len(all_labels))
    for i, col in enumerate(label_cols):
        pos_count = int(np.sum(all_labels[:, i]))
        neg_count = len(all_labels) - pos_count
        print(f"{col:12s}: 正樣本 {pos_count:3d}, 負樣本 {neg_count:3d}, 比例 {pos_count/len(all_labels)*100:.1f}%")

    print("\n=== 模型預測分析 ===")
    for i, col in enumerate(label_cols):
        pred_pos = int(np.sum(all_preds[:, i]))
        true_pos = int(np.sum(all_labels[:, i]))
        print(f"{col:12s}: 預測正樣本 {pred_pos:3d}, 實際正樣本 {true_pos:3d}")
        
        # 分析概率分布
        pos_probs = all_probs[all_labels[:, i] == 1, i]
        neg_probs = all_probs[all_labels[:, i] == 0, i]
        if len(pos_probs) > 0:
            print(f"          正樣本平均概率: {np.mean(pos_probs):.3f}, 最大: {np.max(pos_probs):.3f}")
        if len(neg_probs) > 0:
            print(f"          負樣本平均概率: {np.mean(neg_probs):.3f}, 最大: {np.max(neg_probs):.3f}")

    print("\n=== 詳細分類報告 ===")
    print(classification_report(all_labels, all_preds, target_names=label_cols, zero_division=0))

    # 分析閾值問題
    print("\n=== 閾值敏感性分析 ===")
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for threshold in thresholds:
        preds_thresh = (all_probs > threshold).astype(int)
        print(f"\n閾值 {threshold}:")
        for i, col in enumerate(label_cols):
                    pred_pos = int(np.sum(preds_thresh[:, i]))
        true_pos = int(np.sum(all_labels[:, i]))
        if true_pos > 0:
            recall = np.sum((preds_thresh[:, i] == 1) & (all_labels[:, i] == 1)) / true_pos
            print(f"  {col:12s}: 預測 {pred_pos:3d}, Recall {recall:.3f}")

if __name__ == "__main__":
    analyze_model_predictions("test.csv", "images")
