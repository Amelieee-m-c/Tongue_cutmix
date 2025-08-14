import torch
from torch.utils.data import DataLoader
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import classification_report, f1_score
import numpy as np

def test_with_optimal_thresholds(test_csv, image_root, model_path="swin_best_fold1.pth"):
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']
    
    # 使用優化的閾值設置
    optimal_thresholds = {
        'TonguePale': 0.150,
        'TipSideRed': 0.300,
        'Spot': 0.300,
        'Ecchymosis': 0.150,
        'Crack': 0.400,
        'Toothmark': 0.300,
        'FurThick': 0.400,
        'FurYellow': 0.250
    }
    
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
            
            # 使用優化閾值進行預測
            preds = np.zeros_like(probs)
            for i, col in enumerate(label_cols):
                preds[:, i] = (probs[:, i] > optimal_thresholds[col]).astype(int)
            
            all_preds.append(preds)
            all_labels.append(labels.numpy())
            all_probs.append(probs)

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)

    print("=== 使用優化閾值的測試結果 ===")
    print(classification_report(all_labels, all_preds, target_names=label_cols, zero_division=0))

    # 計算每個類別的 F1 分數
    print("\n=== 各類別 F1 分數 ===")
    for i, col in enumerate(label_cols):
        if np.sum(all_labels[:, i]) > 0:
            f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
            print(f"{col:12s}: F1 = {f1:.3f} (閾值: {optimal_thresholds[col]:.3f})")

    # 計算整體指標
    micro_f1 = f1_score(all_labels, all_preds, average='micro')
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    print(f"\n=== 整體指標 ===")
    print(f"Micro F1: {micro_f1:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")
    print(f"Weighted F1: {weighted_f1:.3f}")

if __name__ == "__main__":
    test_with_optimal_thresholds("test.csv", "images")
