import torch
import os
import sys
import numpy as np
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.model import TCNWithAttention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "saved_models/global_model.pth"
DATA_DIR = "data/processed"

CLIENTS = ["chb01", "chb02","chb05", "chb06", "chb08", "chb09", "chb10", "chb11", "chb12"]


def evaluate():
    print("\n" + "="*50)
    print("Global Model Evaluation")
    print("="*50)

    model = TCNWithAttention(in_channels=23).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_labels = []

    for client in CLIENTS:
        folder = os.path.join(DATA_DIR, client)

        if not os.path.exists(folder):
            print(f"\n  Skipping {client}: folder not found")
            continue

        # Only load individual NPZ files, skip the merged chbXX.npz
        files = sorted([
            f for f in os.listdir(folder)
            if f.endswith(".npz") and f != f"{client}.npz"
        ])

        if not files:
            print(f"\n  Skipping {client}: no NPZ files found")
            continue

        print(f"\n  Processing {client} ({len(files)} files)...")

        client_preds = []
        client_labels = []

        for fname in files:
            file_path = os.path.join(folder, fname)
            try:
                data = np.load(file_path)
                X = data["X"]
                y = data["y"]
            except Exception as e:
                print(f"    Skipping {fname}: {e}")
                continue

            X = torch.tensor(X).float().to(DEVICE)
            y_tensor = torch.tensor(y).long().to(DEVICE)

            with torch.no_grad():
                outputs = model(X)
                # Model outputs raw logits — apply sigmoid then threshold at 0.5
                preds = (torch.sigmoid(outputs) > 0.5).long()

            client_preds.extend(preds.cpu().numpy())
            client_labels.extend(y_tensor.cpu().numpy())

        if not client_labels:
            continue

        # Per-client metrics
        cp = np.array(client_preds)
        cl = np.array(client_labels)
        client_acc = (cp == cl).mean()
        client_seizures = int(cl.sum())
        client_detected = int(((cp == 1) & (cl == 1)).sum())

        print(f"    Samples   : {len(cl)}")
        print(f"    Accuracy  : {client_acc:.4f}")
        print(f"    Seizures  : {client_seizures} total, {client_detected} detected")

        all_preds.extend(client_preds)
        all_labels.extend(client_labels)

    if not all_labels:
        print("\nNo valid data found. Exiting.")
        return

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy    = (tp + tn) / (tp + tn + fp + fn)
    precision   = tp / (tp + fp + 1e-8)
    sensitivity = tp / (tp + fn + 1e-8)   # recall
    specificity = tn / (tn + fp + 1e-8)
    f1          = 2 * precision * sensitivity / (precision + sensitivity + 1e-8)

    n_seizure = int(y_true.sum())
    n_normal  = len(y_true) - n_seizure

    print("\n" + "="*50)
    print("Results Summary")
    print("="*50)
    print(f"  Total samples   : {len(y_true)}")
    print(f"  Seizure samples : {n_seizure} ({100*n_seizure/len(y_true):.2f}%)")
    print(f"  Normal samples  : {n_normal}")
    print()
    print(f"  Accuracy        : {accuracy:.4f}")
    print(f"  Precision       : {precision:.4f}")
    print(f"  Sensitivity     : {sensitivity:.4f}  ← ability to catch seizures")
    print(f"  Specificity     : {specificity:.4f}  ← ability to reject non-seizures")
    print(f"  F1-score        : {f1:.4f}")
    print()
    print("  Confusion Matrix:")
    print(f"    True Negatives  (TN): {tn:6d}  correctly predicted no-seizure")
    print(f"    False Positives (FP): {fp:6d}  wrongly predicted seizure")
    print(f"    False Negatives (FN): {fn:6d}  missed seizures  ← minimize this")
    print(f"    True Positives  (TP): {tp:6d}  correctly detected seizures")
    print("="*50)


if __name__ == "__main__":
    evaluate()