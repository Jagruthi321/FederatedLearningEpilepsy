import argparse
import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.model import TCNWithAttention
from scripts.client_data_loader import load_client_data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS     = 20
BATCH_SIZE = 32
LR         = 1e-3
SAVE_DIR   = "saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)


def load_all_data(patient_id):
    """Load ALL files for this client into a single (X, y) pool."""
    X_all, y_all = [], []
    for X, y in load_client_data(patient_id):
        X_all.append(X)
        y_all.append(y)
    if not X_all:
        return None, None
    return np.concatenate(X_all, axis=0), np.concatenate(y_all, axis=0)


def oversample_seizures(X, y, multiplier=10):
    seizure_idx = np.where(y == 1)[0]
    if len(seizure_idx) == 0:
        return X, y
    X_extra = np.tile(X[seizure_idx], (multiplier - 1, 1, 1))
    y_extra = np.tile(y[seizure_idx], (multiplier - 1,))
    X_out = np.concatenate([X, X_extra], axis=0)
    y_out = np.concatenate([y, y_extra], axis=0)
    idx = np.random.permutation(len(y_out))
    return X_out[idx], y_out[idx]


def evaluate_sensitivity(model, loader):
    model.eval()
    tp, fn = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = (torch.sigmoid(model(xb)) > 0.5).long()
            labels = yb.long()
            tp += int(((preds == 1) & (labels == 1)).sum())
            fn += int(((preds == 0) & (labels == 1)).sum())
    sensitivity = tp / (tp + fn + 1e-8)
    return sensitivity, tp, fn


def train_one_client(patient_id):
    print(f"\n{'='*50}")
    print(f"Training local model for: {patient_id}")
    print(f"{'='*50}")

    # --- 1. Load ONCE ---
    print("  Loading all data...")
    X_all, y_all = load_all_data(patient_id)
    if X_all is None:
        print(f"  No data found for {patient_id}, skipping.")
        return None

    n_seizure = int(y_all.sum())
    n_normal  = len(y_all) - n_seizure

    print(f"  Raw dataset: {len(y_all)} samples, {n_seizure} seizures")

    # --- 2. Compute pos_weight (FIX ✅ no second loading) ---
    if n_seizure == 0:
        print(f"  Warning: no seizure samples, weight=1.0")
        pos_weight = torch.tensor([1.0]).to(DEVICE)
    else:
        weight = n_normal / n_seizure
        print(f"  Class balance -> normal: {n_normal}, seizure: {n_seizure}, pos_weight: {weight:.1f}")
        pos_weight = torch.tensor([weight]).to(DEVICE)

    # --- 3. Oversample ---
    X_all, y_all = oversample_seizures(X_all, y_all, multiplier=10)
    print(f"  After oversampling: {len(y_all)} samples, {int(y_all.sum())} seizures")

    # --- 4. Train/val split ---
    X_t = torch.tensor(X_all).float()
    y_t = torch.tensor(y_all).float()
    dataset = TensorDataset(X_t, y_t)

    val_size   = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # --- 5. Model ---
    model     = TCNWithAttention(in_channels=23).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_sensitivity = 0.0
    best_epoch       = 0
    save_path        = os.path.join(SAVE_DIR, f"{patient_id}_local.pth")

    # --- 6. Training ---
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)

        avg_loss = epoch_loss / train_size

        sensitivity, tp, fn = evaluate_sensitivity(model, val_loader)
        scheduler.step(sensitivity)

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Loss: {avg_loss:.4f} | "
              f"Val sensitivity: {sensitivity:.4f} (TP={tp}, FN={fn})")

        if sensitivity >= best_sensitivity:
            best_sensitivity = sensitivity
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)

    print(f"\n  Done: {patient_id}")
    print(f"  Best sensitivity: {best_sensitivity:.4f} at epoch {best_epoch}")
    print(f"  Saved -> {save_path}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", type=str, required=True)
    args = parser.parse_args()

    train_one_client(args.client)