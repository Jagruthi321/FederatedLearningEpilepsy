import torch
import os
import sys

# Allow running this file as a script:
#   python3 scripts/train_federated.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.model import TCNWithAttention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DIR = "saved_models"
CLIENTS = [
    "chb05", "chb06", "chb08",
    "chb09", "chb10", "chb11", "chb12"
]


def fedavg():
    global_model = TCNWithAttention(in_channels=23).to(DEVICE)
    global_dict = global_model.state_dict()

    client_weights = []

    for client in CLIENTS:
        path = f"{MODEL_DIR}/{client}_local.pth"
        if not os.path.exists(path):
            continue

        state_dict = torch.load(path, map_location=DEVICE)
        client_weights.append(state_dict)
        print(f"Loaded {client}")

    # Average weights
    for key in global_dict.keys():
        global_dict[key] = torch.stack(
            [cw[key] for cw in client_weights], dim=0
        ).mean(dim=0)

    global_model.load_state_dict(global_dict)

    torch.save(global_model.state_dict(), f"{MODEL_DIR}/global_model.pth")
    print("\nGlobal model saved as global_model.pth")


if __name__ == "__main__":
    fedavg()
