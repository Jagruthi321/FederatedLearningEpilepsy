import argparse
import os
import sys

import numpy as np
import torch

from scripts.load_patient_data import load_patient_npzs
from scripts.model import TCNWithAttention

# Allow running this file as a script:
#   python3 scripts/visualize_attention.py --client chb05
# so `from scripts.*` imports work.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _load_one_client_batch(client_id: str, max_windows: int):
    X_list = []
    y_list = []
    for X, y in load_patient_npzs(client_id):
        X_list.append(X)
        y_list.append(y)
        if sum(len(a) for a in X_list) >= max_windows:
            break
    X = np.concatenate(X_list, axis=0)[:max_windows]
    y = np.concatenate(y_list, axis=0)[:max_windows]
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Visualize temporal attention weights from TCNWithAttention.")
    parser.add_argument("--client", type=str, required=True, help="Client ID like chb05")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to saved model checkpoint (.pth).")
    parser.add_argument("--max_windows", type=int, default=128)
    parser.add_argument("--time_axis_sec", type=float, default=5.0, help="Approx window seconds for x-axis.")
    parser.add_argument("--out_png", type=str, default=None, help="Output PNG path.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = os.path.join("saved_models", f"{args.client}_local.pth")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    model = TCNWithAttention(in_channels=23).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    X, _ = _load_one_client_batch(args.client, max_windows=args.max_windows)
    xb = torch.from_numpy(X).float().to(device)  # (B, C, T)

    with torch.no_grad():
        _, attn_weights = model(xb, return_attention=True)  # (B, T)

    attn_mean = attn_weights.mean(dim=0).detach().cpu().numpy()  # (T,)

    if args.out_png is None:
        out_png = os.path.join("saved_models", f"attention_{args.client}.png")
    else:
        out_png = args.out_png

    try:
        import matplotlib.pyplot as plt

        T = attn_mean.shape[0]
        t = np.linspace(0, args.time_axis_sec, T, endpoint=False)

        plt.figure(figsize=(10, 4))
        plt.plot(t, attn_mean, linewidth=2)
        plt.xlabel("Time in window (sec)")
        plt.ylabel("Mean attention weight")
        plt.title(f"Temporal attention (mean) - {args.client}")
        plt.tight_layout()
        plt.savefig(out_png, dpi=160)
        plt.close()
        print(f"Saved attention plot -> {out_png}")
    except Exception:
        top_idx = np.argsort(attn_mean)[::-1][:10]
        print("Top attention time indices (matplotlib unavailable):")
        for idx in top_idx:
            print(f"  idx={idx} weight={attn_mean[idx]:.6f}")
        print("No PNG produced.")


if __name__ == "__main__":
    main()

