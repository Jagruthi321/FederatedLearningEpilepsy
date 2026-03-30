import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset

# Allow running this file as a script:
#   python3 scripts/train_local.py --client chb05
# so `from scripts.model import ...` works by adding the project root to sys.path.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.model import TCNWithAttention
from scripts.client_data_loader import load_client_data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5
BATCH_SIZE = 64
LR = 1e-3

SAVE_DIR = "saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)


def train_one_client(patient_id):
    print(f"\nTraining local model for {patient_id}")

    model = TCNWithAttention(in_channels=23).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.BCEWithLogitsLoss()

    model.train()
    total_samples = 0
    data_seen = False

    for X, y in load_client_data(patient_id):
        data_seen = True

        # X is expected as (num_windows, channels, time)
        X = torch.from_numpy(X).float().to(DEVICE)
        y = torch.from_numpy(y).float().to(DEVICE)

        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        for epoch in range(EPOCHS):
            epoch_loss = 0.0

            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * xb.size(0)

            print(
                f"  Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {epoch_loss / len(dataset):.4f}"
            )

        total_samples += len(dataset)

    if not data_seen:
        print(f"No data found for {patient_id}, skipping training.")
        return None

    print(f"Finished {patient_id} | samples used: {total_samples}")

    # ✅ SAVE LOCAL MODEL
    save_path = f"{SAVE_DIR}/{patient_id}_local.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Saved local model to {save_path}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--client",
        type=str,
        required=True,
        help="Client ID like chb05, chb06"
    )
    args = parser.parse_args()

    train_one_client(args.client)
