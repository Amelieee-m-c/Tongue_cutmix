import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from dataset import TongueDataset
from model import SwinClassifierWithBranches  # 三分支模型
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

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def cutmix_segmentation(images, masks, alpha=1.0):
    indices = torch.randperm(images.size(0))
    shuffled_images = images[indices]
    shuffled_masks = masks[indices]

    lam = np.random.beta(alpha, alpha)
    bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)

    images[:, :, bbx1:bbx2, bby1:bby2] = shuffled_images[:, :, bbx1:bbx2, bby1:bby2]
    masks[:, :, bbx1:bbx2, bby1:bby2] = shuffled_masks[:, :, bbx1:bbx2, bby1:bby2]

    return images, masks

def cutmix_three_branches(x_whole, x_body, x_edge, alpha=1.0):
    """
    Apply CutMix to three branches simultaneously with the same cut region
    """
    batch_size = x_whole.size(0)
    indices = torch.randperm(batch_size)
    
    # Get the same cut region for all three branches
    lam = np.random.beta(alpha, alpha)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x_whole.size(), lam)
    

    
    # Create copies to avoid modifying original tensors
    x_whole_mixed = x_whole.clone()
    x_body_mixed = x_body.clone()
    x_edge_mixed = x_edge.clone()
    
    # Apply the same cut to all three branches
    x_whole_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_whole[indices, :, bbx1:bbx2, bby1:bby2]
    x_body_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_body[indices, :, bbx1:bbx2, bby1:bby2]
    x_edge_mixed[:, :, bbx1:bbx2, bby1:bby2] = x_edge[indices, :, bbx1:bbx2, bby1:bby2]
    
    return x_whole_mixed, x_body_mixed, x_edge_mixed

def compute_alpha_weights(csv_file, label_cols):
    df = pd.read_csv(csv_file)
    pos_counts = np.array([df[col].sum() + 1e-5 for col in label_cols])
    median_freq = np.median(pos_counts)
    alpha_weights = median_freq / pos_counts
    return torch.tensor(alpha_weights, dtype=torch.float32)

def train_model(train_csv, val_csv, image_root, label_cols,
                num_epochs=10, batch_size=4, lr=1e-4, model_path="swin_best.pth", use_cutmix=True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = TongueDataset(train_csv, image_root, label_cols)
    val_set = TongueDataset(val_csv, image_root, label_cols)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    model = SwinClassifierWithBranches(num_classes=len(label_cols))
    model.to(device)

    alpha_weights = compute_alpha_weights(train_csv, label_cols)
    criterion = nn.BCEWithLogitsLoss(pos_weight=alpha_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    best_f1 = 0
    for epoch in range(num_epochs):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} Training", leave=False)

        for (x_whole, x_body, x_edge), labels in loop:
            x_whole = x_whole.to(device)
            x_body = x_body.to(device)
            x_edge = x_edge.to(device)
            labels = labels.to(device)

            # Apply CutMix with 50% probability if enabled
            if use_cutmix and np.random.random() < 0.5:
                x_whole, x_body, x_edge = cutmix_three_branches(x_whole, x_body, x_edge, alpha=1.0)

            optimizer.zero_grad()
            outputs = model(x_whole, x_body, x_edge)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())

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
        f1 = f1_score(all_labels, all_preds, average='micro')
        print(f"Epoch {epoch+1}, Val Micro F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), model_path)
            print(f"✅ Saved best model to {model_path}")

if __name__ == "__main__":
    label_cols = ['TonguePale', 'TipSideRed', 'Spot', 'Ecchymosis',
                  'Crack', 'Toothmark', 'FurThick', 'FurYellow']

    for i in range(1, 6):
        train_csv = f"train_fold{i}.csv"
        val_csv = f"val_fold{i}.csv"
        model_path = f"swin_best_fold{i}.pth"
        print(f"\n====== Training Fold {i} ======")
        train_model(train_csv, val_csv, "images", label_cols, model_path=model_path, use_cutmix=True)
        
