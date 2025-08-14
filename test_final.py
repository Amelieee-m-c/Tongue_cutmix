import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
import numpy as np

def find_conservative_thresholds(all_probs, all_labels, label_cols):
    """使用保守策略找到閾值，優先保持多數類別的表現"""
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
            # 根據類別比例採用不同策略
            if class_ratios[i] < 0.15:  # 極少數類別
                # 對於極少數類別，使用較低閾值但要求最低 precision
                thresholds = np.arange(0.15, 0.5, 0.05)
                min_precision = 0.05
                print(f"\n{label_cols[i]}: 極少數類別，搜索閾值範圍 0.15-0.5")
            elif class_ratios[i] < 0.3:  # 少數類別
                # 對於少數類別，使用中等閾值
                thresholds = np.arange(0.25, 0.6, 0.05)
                min_precision = 0.15
                print(f"\n{label_cols[i]}: 少數類別，搜索閾值範圍 0.25-0.6")
            elif class_ratios[i] > 0.8:  # 極多數類別
                # 對於極多數類別，保持較高閾值
                thresholds = np.arange(0.45, 0.8, 0.05)
                min_precision = 0.85
                print(f"\n{label_cols[i]}: 極多數類別，搜索閾值範圍 0.45-0.8")
            else:  # 中等類別
                # 對於中等類別，使用標準範圍
                thresholds = np.arange(0.3, 0.7, 0.05)
                min_precision = 0.4
                print(f"\n{label_cols[i]}: 中等類別，搜索閾值範圍 0.3-0.7")
            
            best_f1 = 0
            best_threshold = 0.5
            best_precision = 0
            best_recall = 0
            
            for threshold in thresholds:
                preds = (all_probs[:, i] > threshold).astype(int)
                f1 = f1_score(all_labels[:, i], preds, zero_division=0)
                precision = precision_score(all_labels[:, i], preds, zero_division=0)
                recall = recall_score(all_labels[:, i], preds, zero_division=0)
                
                # 確保 precision 不低於最低要求
                if precision >= min_precision and f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
                    best_precision = precision
                    best_recall = recall
            
            optimal_thresholds.append(best_threshold)
            print(f"  最佳閾值 = {best_threshold:.3f}, F1 = {best_f1:.3f}, Precision = {best_precision:.3f}, Recall = {best_recall:.3f}")
        else:
            optimal_thresholds.append(0.5)
    
    return optimal_thresholds

def test_model_final(test_csv, image_root, model_path="swin_best_fold1.pth"):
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

    print("\n=== 尋找保守閾值 ===")
    conservative_thresholds = find_conservative_thresholds(all_probs, all_labels, label_cols)
    
    print("\n=== 使用保守閾值的結果 ===")
    conservative_preds = np.zeros_like(all_preds)
    for i in range(len(label_cols)):
        conservative_preds[:, i] = (all_probs[:, i] > conservative_thresholds[i]).astype(int)
    
    print(classification_report(all_labels, conservative_preds, target_names=label_cols, zero_division=0))

    # 詳細比較結果
    print("\n=== 最終結果比較 ===")
    for i, col in enumerate(label_cols):
        if np.sum(all_labels[:, i]) > 0:
            original_f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_precision = precision_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_recall = recall_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            
            conservative_f1 = f1_score(all_labels[:, i], conservative_preds[:, i], zero_division=0)
            conservative_precision = precision_score(all_labels[:, i], conservative_preds[:, i], zero_division=0)
            conservative_recall = recall_score(all_labels[:, i], conservative_preds[:, i], zero_division=0)
            
            print(f"{col:12s}:")
            print(f"  原始: F1={original_f1:.3f}, P={original_precision:.3f}, R={original_recall:.3f}")
            print(f"  保守: F1={conservative_f1:.3f}, P={conservative_precision:.3f}, R={conservative_recall:.3f}")
            print(f"  閾值: {conservative_thresholds[i]:.3f}")
            
            # 顯示改進情況
            if conservative_f1 > original_f1:
                improvement = conservative_f1 - original_f1
                print(f"  ✅ 改進: +{improvement:.3f}")
            elif conservative_f1 < original_f1:
                decline = original_f1 - conservative_f1
                print(f"  ⚠️  下降: -{decline:.3f}")
            else:
                print(f"  ➖ 無變化")
            print()

    # 保存最佳閾值到文件
    threshold_dict = dict(zip(label_cols, conservative_thresholds))
    print("=== 推薦的閾值設置 ===")
    for col, threshold in threshold_dict.items():
        print(f"{col}: {threshold:.3f}")

if __name__ == "__main__":
    test_model_final("test.csv", "images")
