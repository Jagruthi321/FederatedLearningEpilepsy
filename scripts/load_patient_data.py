import os
import numpy as np
from pathlib import Path


def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback

def load_patient_npzs(patient_id, processed_dir=None):
    """
    Generator that yields (X, y) from each NPZ of a patient
    """
    if processed_dir is None:
        processed_dir = _resolve_path("processed_data", "data/processed")
    patient_dir = os.path.join(processed_dir, patient_id)

    if not os.path.isdir(patient_dir):
        raise ValueError(f"Patient folder not found: {patient_dir}")

    npz_files = sorted([
        f for f in os.listdir(patient_dir)
        if f.endswith(".npz") and not f.startswith(patient_id + ".")
    ])

    if len(npz_files) == 0:
        raise ValueError(f"No NPZ files found for {patient_id}")

    print(f"Loading patient {patient_id} with {len(npz_files)} files")

    for fname in npz_files:
        path = os.path.join(patient_dir, fname)
        data = np.load(path)
        X = data["X"]
        y = data["y"]

        print(f"  Loaded {fname} | X: {X.shape}, y: {y.shape}")
        yield X, y

        # free memory
        del data, X, y
