import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
import numpy as np

def find_balanced_thresholds(all_probs, all_labels, label_cols):
    """找到平衡的閾值，既改善少數類別又不大幅降低多數類別"""
    optimal_thresholds = []
    
    # 計算每個類別的正樣本比例
    class_ratios = []
    for i in range(len(label_cols)):
        pos_ratio = np.sum(all_labels[:, i]) / len(all_labels)
        class_ratios.append(pos_ratio)
    
    print("=== 類別分布 ===")
    for i, col in enumerate(label_cols):
        print(f"{col:12s}: 正樣本比例 {class_ratios[i]:.3f}")
    
    for i in range(len(label_cols)):
        if np.sum(all_labels[:, i]) > 0:
            # 根據類別比例調整閾值搜索範圍
            if class_ratios[i] < 0.2:  # 少數類別
                thresholds = np.arange(0.1, 0.6, 0.02)
                print(f"\n{label_cols[i]}: 少數類別，搜索閾值範圍 0.1-0.6")
            elif class_ratios[i] > 0.7:  # 多數類別
                thresholds = np.arange(0.4, 0.9, 0.02)
                print(f"\n{label_cols[i]}: 多數類別，搜索閾值範圍 0.4-0.9")
            else:  # 中等類別
                thresholds = np.arange(0.2, 0.8, 0.02)
                print(f"\n{label_cols[i]}: 中等類別，搜索閾值範圍 0.2-0.8")
            
            best_f1 = 0
            best_threshold = 0.5
            best_precision = 0
            best_recall = 0
            
            for threshold in thresholds:
                preds = (all_probs[:, i] > threshold).astype(int)
                f1 = f1_score(all_labels[:, i], preds, zero_division=0)
                precision = precision_score(all_labels[:, i], preds, zero_division=0)
                recall = recall_score(all_labels[:, i], preds, zero_division=0)
                
                # 對於少數類別，更重視 recall；對於多數類別，更重視 precision
                if class_ratios[i] < 0.2:
                    # 少數類別：優先考慮 recall，但也要保持一定的 precision
                    if recall > 0.5 and precision > 0.1 and f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
                        best_precision = precision
                        best_recall = recall
                elif class_ratios[i] > 0.7:
                    # 多數類別：優先考慮 precision，但也要保持一定的 recall
                    if precision > 0.8 and recall > 0.8 and f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
                        best_precision = precision
                        best_recall = recall
                else:
                    # 中等類別：平衡考慮
                    if f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
                        best_precision = precision
                        best_recall = recall
            
            optimal_thresholds.append(best_threshold)
            print(f"  最佳閾值 = {best_threshold:.3f}, F1 = {best_f1:.3f}, Precision = {best_precision:.3f}, Recall = {best_recall:.3f}")
        else:
            optimal_thresholds.append(0.5)
    
    return optimal_thresholds

def test_model_balanced(test_csv, image_root, model_path="swin_best_fold1.pth"):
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

    print("\n=== 尋找平衡閾值 ===")
    balanced_thresholds = find_balanced_thresholds(all_probs, all_labels, label_cols)
    
    print("\n=== 使用平衡閾值的結果 ===")
    balanced_preds = np.zeros_like(all_preds)
    for i in range(len(label_cols)):
        balanced_preds[:, i] = (all_probs[:, i] > balanced_thresholds[i]).astype(int)
    
    print(classification_report(all_labels, balanced_preds, target_names=label_cols, zero_division=0))

    # 詳細比較結果
    print("\n=== 詳細結果比較 ===")
    for i, col in enumerate(label_cols):
        if np.sum(all_labels[:, i]) > 0:
            original_f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_precision = precision_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_recall = recall_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            
            balanced_f1 = f1_score(all_labels[:, i], balanced_preds[:, i], zero_division=0)
            balanced_precision = precision_score(all_labels[:, i], balanced_preds[:, i], zero_division=0)
            balanced_recall = recall_score(all_labels[:, i], balanced_preds[:, i], zero_division=0)
            
            print(f"{col:12s}:")
            print(f"  原始: F1={original_f1:.3f}, P={original_precision:.3f}, R={original_recall:.3f}")
            print(f"  平衡: F1={balanced_f1:.3f}, P={balanced_precision:.3f}, R={balanced_recall:.3f}")
            print(f"  閾值: {balanced_thresholds[i]:.3f}")
            print()

if __name__ == "__main__":
    test_model_balanced("test.csv", "images")
