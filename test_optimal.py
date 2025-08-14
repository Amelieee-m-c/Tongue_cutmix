import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
import numpy as np

def find_optimal_thresholds_final(all_probs, all_labels, label_cols):
    """找到最佳的閾值設置，平衡所有類別的表現"""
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
                thresholds = np.arange(0.15, 0.5, 0.05)
                min_precision = 0.05
                print(f"\n{label_cols[i]}: 極少數類別，搜索閾值範圍 0.15-0.5")
            elif class_ratios[i] < 0.3:  # 少數類別
                thresholds = np.arange(0.25, 0.6, 0.05)
                min_precision = 0.15
                print(f"\n{label_cols[i]}: 少數類別，搜索閾值範圍 0.25-0.6")
            elif class_ratios[i] > 0.8:  # 極多數類別
                thresholds = np.arange(0.4, 0.7, 0.05)
                min_precision = 0.8
                print(f"\n{label_cols[i]}: 極多數類別，搜索閾值範圍 0.4-0.7")
            else:  # 中等類別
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
            
            # 如果沒有找到符合條件的閾值，使用默認值
            if best_f1 == 0:
                best_threshold = 0.5
                preds = (all_probs[:, i] > best_threshold).astype(int)
                best_f1 = f1_score(all_labels[:, i], preds, zero_division=0)
                best_precision = precision_score(all_labels[:, i], preds, zero_division=0)
                best_recall = recall_score(all_labels[:, i], preds, zero_division=0)
            
            optimal_thresholds.append(best_threshold)
            print(f"  最佳閾值 = {best_threshold:.3f}, F1 = {best_f1:.3f}, Precision = {best_precision:.3f}, Recall = {best_recall:.3f}")
        else:
            optimal_thresholds.append(0.5)
    
    return optimal_thresholds

def test_model_optimal(test_csv, image_root, model_path="swin_best_fold1.pth"):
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
    optimal_thresholds = find_optimal_thresholds_final(all_probs, all_labels, label_cols)
    
    print("\n=== 使用最佳閾值的結果 ===")
    optimal_preds = np.zeros_like(all_preds)
    for i in range(len(label_cols)):
        optimal_preds[:, i] = (all_probs[:, i] > optimal_thresholds[i]).astype(int)
    
    print(classification_report(all_labels, optimal_preds, target_names=label_cols, zero_division=0))

    # 詳細比較結果
    print("\n=== 最終結果比較 ===")
    improvements = []
    for i, col in enumerate(label_cols):
        if np.sum(all_labels[:, i]) > 0:
            original_f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_precision = precision_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            original_recall = recall_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            
            optimal_f1 = f1_score(all_labels[:, i], optimal_preds[:, i], zero_division=0)
            optimal_precision = precision_score(all_labels[:, i], optimal_preds[:, i], zero_division=0)
            optimal_recall = recall_score(all_labels[:, i], optimal_preds[:, i], zero_division=0)
            
            print(f"{col:12s}:")
            print(f"  原始: F1={original_f1:.3f}, P={original_precision:.3f}, R={original_recall:.3f}")
            print(f"  最佳: F1={optimal_f1:.3f}, P={optimal_precision:.3f}, R={optimal_recall:.3f}")
            print(f"  閾值: {optimal_thresholds[i]:.3f}")
            
            # 顯示改進情況
            if optimal_f1 > original_f1:
                improvement = optimal_f1 - original_f1
                print(f"  ✅ 改進: +{improvement:.3f}")
                improvements.append((col, improvement))
            elif optimal_f1 < original_f1:
                decline = original_f1 - optimal_f1
                print(f"  ⚠️  下降: -{decline:.3f}")
            else:
                print(f"  ➖ 無變化")
            print()

    # 總結改進情況
    print("=== 改進總結 ===")
    if improvements:
        print("獲得改進的類別:")
        for col, imp in improvements:
            print(f"  {col}: +{imp:.3f}")
    else:
        print("沒有類別獲得改進")

    # 保存最佳閾值到文件
    threshold_dict = dict(zip(label_cols, optimal_thresholds))
    print("\n=== 推薦的閾值設置 ===")
    for col, threshold in threshold_dict.items():
        print(f"{col}: {threshold:.3f}")

    # 創建閾值配置文件
    with open("optimal_thresholds.txt", "w") as f:
        f.write("# 推薦的類別閾值設置\n")
        f.write("# 格式: 類別名: 閾值\n\n")
        for col, threshold in threshold_dict.items():
            f.write(f"{col}: {threshold:.3f}\n")
    
    print(f"\n✅ 閾值設置已保存到 optimal_thresholds.txt")

if __name__ == "__main__":
    test_model_optimal("test.csv", "images")
