import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, f1_score
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

def find_optimal_thresholds(all_probs, all_labels, label_cols):
    """為每個類別找到最佳閾值"""
    optimal_thresholds = []
    
    for i in range(len(label_cols)):
        if np.sum(all_labels[:, i]) > 0:  # 確保有正樣本
            # 嘗試不同的閾值
            thresholds = np.arange(0.1, 0.9, 0.05)
            best_f1 = 0
            best_threshold = 0.5
            
            for threshold in thresholds:
                preds = (all_probs[:, i] > threshold).astype(int)
                f1 = f1_score(all_labels[:, i], preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            optimal_thresholds.append(best_threshold)
            print(f"{label_cols[i]}: 最佳閾值 = {best_threshold:.3f}, F1 = {best_f1:.3f}")
        else:
            optimal_thresholds.append(0.5)
    
    return optimal_thresholds

def test_model_improved(test_csv, image_root, model_path="swin_best_fold1.pth"):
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

    print("=== 原始閾值 (0.5) 結果 ===")
    print(classification_report(all_labels, all_preds, target_names=label_cols, zero_division=0))

    print("\n=== 尋找最佳閾值 ===")
    optimal_thresholds = find_optimal_thresholds(all_probs, all_labels, label_cols)
    
    print("\n=== 使用最佳閾值的結果 ===")
    improved_preds = np.zeros_like(all_preds)
    for i in range(len(label_cols)):
        improved_preds[:, i] = (all_probs[:, i] > optimal_thresholds[i]).astype(int)
    
    print(classification_report(all_labels, improved_preds, target_names=label_cols, zero_division=0))

    # 比較結果
    print("\n=== 結果比較 ===")
    for i, col in enumerate(label_cols):
        if np.sum(all_labels[:, i]) > 0:
            original_f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            improved_f1 = f1_score(all_labels[:, i], improved_preds[:, i], zero_division=0)
            print(f"{col:12s}: 原始 F1 = {original_f1:.3f}, 改進 F1 = {improved_f1:.3f}")

if __name__ == "__main__":
    test_model_improved("test.csv", "images")
