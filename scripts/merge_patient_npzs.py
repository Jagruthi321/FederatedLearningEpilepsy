import os
import numpy as np
from pathlib import Path


def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback

BASE_DIR = _resolve_path("processed_data", "data/processed")

patients = sorted(os.listdir(BASE_DIR))

# Skip list: patients you know you want to skip OR already merged
skip_patients = ["chb01", "chb02", "chb03", "chb04"]  # add more if needed

for patient in patients:
    patient_dir = os.path.join(BASE_DIR, patient)
    if not os.path.isdir(patient_dir):
        continue

    # Skip if patient in skip list or merged file already exists
    merged_file = os.path.join(patient_dir, f"{patient}.npz")
    if patient in skip_patients or os.path.exists(merged_file):
        print(f"\nSkipping patient {patient}")
        continue

    print(f"\nMerging patient {patient}")

    X_all, y_all = [], []

    files = sorted([
        f for f in os.listdir(patient_dir)
        if f.endswith(".npz") and f != f"{patient}.npz"
    ])

    print(f"  Found {len(files)} files")

    for i, file in enumerate(files, 1):
        path = os.path.join(patient_dir, file)
        try:
            data = np.load(path)
            X_all.append(data["X"])
            y_all.append(data["y"])
            print(f"   [{i}/{len(files)}] loaded {file}")
        except Exception as e:
            print(f"   ⚠️ Skipped {file}: {e}")

    if not X_all:
        print("  ❌ No valid files found, skipping")
        continue

    print("  Concatenating arrays...")
    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    np.savez_compressed(merged_file, X=X_all, y=y_all)

    print(f"  ✅ Saved {merged_file}")
    print(f"     X shape: {X_all.shape}, y shape: {y_all.shape}")
