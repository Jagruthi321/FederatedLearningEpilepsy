import os
import numpy as np
from pathlib import Path


def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback

PROCESSED_DIR = _resolve_path("processed_data", "data/processed")

MERGED_CLIENTS = ["chb01", "chb02", "chb03", "chb04"]

def load_client_data(client_id):
    client_dir = os.path.join(PROCESSED_DIR, client_id)

    # -------- MERGED CLIENTS --------
    if client_id in MERGED_CLIENTS:
        merged_path = os.path.join(client_dir, f"{client_id}.npz")

        if not os.path.exists(merged_path):
            raise FileNotFoundError(f"Merged file not found for {client_id}")

        data = np.load(merged_path)
        yield data["X"], data["y"]
        return

    # -------- STREAMED CLIENTS --------
    npz_files = sorted(
        f for f in os.listdir(client_dir)
        if f.endswith(".npz") and not f.endswith(f"{client_id}.npz")
    )

    print(f"Loading patient {client_id} with {len(npz_files)} files")

    for f in npz_files:
        path = os.path.join(client_dir, f)
        data = np.load(path)
        yield data["X"], data["y"]
