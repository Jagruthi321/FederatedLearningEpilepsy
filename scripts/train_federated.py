import torch
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.model import TCNWithAttention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DIR = "saved_models"

# All 11 clients — chb01-04 use merged npz, chb05+ use streamed npz
CLIENTS = [
    "chb01", "chb02", "chb03", "chb04",
    "chb05", "chb06", "chb08",
    "chb09", "chb10", "chb11", "chb12"
]


def fedavg():
    print("\n" + "="*50)
    print("Federated Averaging (FedAvg)")
    print("="*50)

    global_model = TCNWithAttention(in_channels=23).to(DEVICE)
    global_dict = global_model.state_dict()
    expected_keys = set(global_dict.keys())

    client_weights = []

    for client in CLIENTS:
        path = os.path.join(MODEL_DIR, f"{client}_local.pth")

        if not os.path.exists(path):
            print(f"  Skipping {client}: checkpoint not found")
            continue

        state_dict = torch.load(path, map_location=DEVICE)
        actual_keys = set(state_dict.keys())

        if actual_keys != expected_keys:
            missing = list(expected_keys - actual_keys)[:3]
            extra = list(actual_keys - expected_keys)[:3]
            print(f"  Skipping {client}: architecture mismatch")
            print(f"    Missing : {missing}")
            print(f"    Extra   : {extra}")
            print(f"    -> Delete saved_models/{client}_local.pth and retrain")
            continue

        client_weights.append(state_dict)
        print(f"  Loaded {client}")

    if not client_weights:
        print("\nNo valid client checkpoints found.")
        print("Please retrain all clients first using train_local.py")
        return

    print(f"\nAggregating {len(client_weights)} client models...")

    for key in global_dict.keys():
        global_dict[key] = torch.stack(
            [cw[key].float() for cw in client_weights], dim=0
        ).mean(dim=0)

    global_model.load_state_dict(global_dict)

    out_path = os.path.join(MODEL_DIR, "global_model.pth")
    torch.save(global_model.state_dict(), out_path)
    print(f"Global model saved -> {out_path}")
    print(f"Clients included   : {len(client_weights)} / {len(CLIENTS)}")


if __name__ == "__main__":
    fedavg()