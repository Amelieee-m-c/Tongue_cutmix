import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from dataset import TongueDataset
from model import SwinClassifierWithBranches
from sklearn.metrics import f1_score
import numpy as np
import pandas as pd
from tqdm import tqdm

def rand_bbox(size, lam):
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
    
    return x_whole_mixed, x_body_mixed, x_edge_mixed

def compute_class_weights(csv_file, label_cols):
    """計算更強的類別權重來處理不平衡"""
    df = pd.read_csv(csv_file)
    total_samples = len(df)
    
    weights = []
    for col in label_cols:
        pos_count = df[col].sum()
        neg_count = total_samples - pos_count
        
        # 使用更強的權重計算
        if pos_count > 0:
            pos_weight = neg_count / pos_count
            # 限制權重範圍，避免過度補償
            pos_weight = min(pos_weight, 10.0)
        else:
            pos_weight = 1.0
            
        weights.append(pos_weight)
    
    print("類別權重:", dict(zip(label_cols, weights)))
    return torch.tensor(weights, dtype=torch.float32)

def focal_loss(pred, target, alpha=1, gamma=2):
    """Focal Loss 來處理類別不平衡"""
    bce_loss = nn.BCEWithLogitsLoss(reduction='none')(pred, target)
    pt = torch.exp(-bce_loss)
    focal_loss = alpha * (1-pt)**gamma * bce_loss
    return focal_loss.mean()

def train_model_improved(train_csv, val_csv, image_root, label_cols,
                        num_epochs=15, batch_size=4, lr=1e-4, model_path="swin_improved.pth"):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")

    train_set = TongueDataset(train_csv, image_root, label_cols)
    val_set = TongueDataset(val_csv, image_root, label_cols)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    model = SwinClassifierWithBranches(num_classes=len(label_cols))
    model.to(device)

    # 使用 Focal Loss 替代 BCEWithLogitsLoss
    criterion = focal_loss
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_f1 = 0
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} Training", leave=False)

        for (x_whole, x_body, x_edge), labels in loop:
            x_whole = x_whole.to(device)
            x_body = x_body.to(device)
            x_edge = x_edge.to(device)
            labels = labels.to(device)

            # 降低 CutMix 概率，避免過度增強
            if np.random.random() < 0.3:
                x_whole, x_body, x_edge = cutmix_three_branches(x_whole, x_body, x_edge, alpha=1.0)

            optimizer.zero_grad()
            outputs = model(x_whole, x_body, x_edge)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")

        # 驗證
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for (x_whole, x_body, x_edge), labels in val_loader:
                x_whole = x_whole.to(device)
                x_body = x_body.to(device)
                x_edge = x_edge.to(device)
                labels = labels.to(device)

                outputs = model(x_whole, x_body, x_edge)
                preds = torch.sigmoid(outputs).cpu().numpy()
                preds = (preds > 0.5).astype(int)

                all_preds.append(preds)
                all_labels.append(labels.cpu().numpy())

        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        # 計算每個類別的 F1 分數
        f1_scores = []
        for i in range(len(label_cols)):
            if np.sum(all_labels[:, i]) > 0:  # 確保有正樣本
                f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
                f1_scores.append(f1)
                print(f"  {label_cols[i]}: F1 = {f1:.3f}")
        
        micro_f1 = f1_score(all_labels, all_preds, average='micro')
        macro_f1 = f1_score(all_labels, all_preds, average='macro')
        
        print(f"Epoch {epoch+1}, Micro F1: {micro_f1:.4f}, Macro F1: {macro_f1:.4f}")
        
        # 使用 macro F1 作為保存標準
        scheduler.step(macro_f1)
        
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), model_path)
            print(f"✅ Saved best model (Macro F1: {best_f1:.4f}) to {model_path}")

if __name__ == "__main__":
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']

    for i in range(1, 6):
        train_csv = f"train_fold{i}.csv"
        val_csv = f"val_fold{i}.csv"
        model_path = f"swin_improved_fold{i}.pth"
        print(f"\n====== Training Improved Fold {i} ======")
        train_model_improved(train_csv, val_csv, "images", label_cols, model_path=model_path)
