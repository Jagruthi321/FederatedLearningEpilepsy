import os
import gc
from pathlib import Path
import warnings
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import mne

# ---------------- CONFIG ---------------- #
# Prefer the folder names requested in `spec.md` (raw_data/metadata/processed_data),
# but keep backward compatibility with the existing `data/*` layout.
def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback


DATA_DIR = _resolve_path("raw_data", "data/raw")
ANNOTATION_FILE = _resolve_path(
    "metadata/seizure_annotations.csv", "data/metadata/seizure_annotations.csv"
)
OUTPUT_DIR = _resolve_path("processed_data", "data/processed")

SFREQ = 256  # Sampling frequency
WINDOW_SIZE = 5  # seconds
STEP_SIZE = 5  # seconds

# seconds before seizure_start_sec to label as preictal
PREICTAL_WINDOW_SEC = 30

# Preprocessing parameters
TARGET_N_CHANNELS = 23  # enforce fixed channel count for consistent model input
EXCLUDE_ICTAL_WINDOWS = True  # drop windows within [seizure_start_sec, seizure_end_sec)
NORMALIZE = True
NORMALIZATION_MODE = "per_window_zscore"  # z-score per channel, per window
Z_SCORE_CLIP = 5.0  # clip z-scores to reduce influence of artifacts

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------- #

print("Loading seizure annotations...")
annotations = pd.read_csv(ANNOTATION_FILE)

annotations_by_file = {}
for _, r in annotations.iterrows():
    fn = r["file_name"]
    seizure_start = float(r["seizure_start_sec"])
    seizure_end = float(r["seizure_end_sec"])
    annotations_by_file.setdefault(fn, []).append((seizure_start, seizure_end))

def _window_label(annotations_by_file: dict, file_name: str, start_sec: float, end_sec: float):
    """
    Binary labeling:
      - 1 if window midpoint lies within [seizure_start_sec - PREICTAL_WINDOW_SEC, seizure_start_sec)
      - 0 if outside preictal
      - None if inside ictal and EXCLUDE_ICTAL_WINDOWS is True
    """
    mid = 0.5 * (start_sec + end_sec)
    preictal = False
    ictal = False

    for seizure_start, seizure_end in annotations_by_file.get(file_name, []):
        pre_start = max(0.0, seizure_start - PREICTAL_WINDOW_SEC)
        if pre_start <= mid < seizure_start:
            preictal = True
        if seizure_start <= mid < seizure_end:
            ictal = True

    if preictal:
        return 1
    if ictal and EXCLUDE_ICTAL_WINDOWS:
        return None
    return 0


def _pad_or_truncate_channels(window: np.ndarray, target_n_channels: int) -> np.ndarray:
    """
    window: shape (n_channels, time)
    returns: shape (target_n_channels, time)
    """
    n_ch, t = window.shape
    if n_ch == target_n_channels:
        return window
    if n_ch > target_n_channels:
        return window[:target_n_channels, :]
    padded = np.zeros((target_n_channels - n_ch, t), dtype=window.dtype)
    return np.concatenate([window, padded], axis=0)


def _normalize_window(window: np.ndarray) -> np.ndarray:
    # window: shape (channels, time)
    if not NORMALIZE:
        return window.astype(np.float32, copy=False)

    if NORMALIZATION_MODE == "per_window_zscore":
        mean = window.mean(axis=1, keepdims=True)
        std = window.std(axis=1, keepdims=True)
        std = np.maximum(std, 1e-6)
        z = (window - mean) / std
        if Z_SCORE_CLIP is not None:
            z = np.clip(z, -Z_SCORE_CLIP, Z_SCORE_CLIP)
        return z.astype(np.float32, copy=False)

    raise ValueError(f"Unsupported NORMALIZATION_MODE: {NORMALIZATION_MODE}")


def process_edf(patient_id, edf_path, annotations_by_file: dict):
    file_name = os.path.basename(edf_path)
    print(f"Processing {file_name}")

    raw = None
    data = None
    try:
        # Suppress noisy but non-fatal duplicate-channel warnings from MNE.
        # We handle duplicates deterministically below.
        warnings.filterwarnings(
            "ignore",
            message=r"Channel names are not unique*",
            category=RuntimeWarning,
        )
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        raw.load_data()
        raw.pick_types(eeg=True)

        # Fix duplicate channel names safely
        # MNE already warns here; we ensure uniqueness deterministically so
        # downstream steps (channel selection / padding) behave consistently.
        ch_names = list(raw.info["ch_names"])
        counts = Counter(ch_names)
        seen = defaultdict(int)

        def _rename(ch: str) -> str:
            if counts[ch] == 1:
                return ch
            seen[ch] += 1
            return f"{ch}-{seen[ch]}"

        raw.rename_channels(_rename)

        data = raw.get_data()
        n_channels, n_samples = data.shape

        win_len = int(WINDOW_SIZE * SFREQ)
        step_len = int(STEP_SIZE * SFREQ)
        if n_samples < win_len:
            print(f"  Skipping {file_name}: too short for one window")
            return

        X, y = [], []

        for start in range(0, n_samples - win_len + 1, step_len):
            end = start + win_len
            label = _window_label(
                annotations_by_file=annotations_by_file,
                file_name=file_name,
                start_sec=start / SFREQ,
                end_sec=end / SFREQ,
            )
            if label is None:
                continue

            window = data[:, start:end]
            window = _pad_or_truncate_channels(window, TARGET_N_CHANNELS)
            window = _normalize_window(window)
            X.append(window)
            y.append(label)

        if not X:
            print(f"  No valid windows produced for {file_name}")
            return

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int8)

        out_patient_dir = os.path.join(OUTPUT_DIR, patient_id)
        os.makedirs(out_patient_dir, exist_ok=True)
        out_file = f"{patient_id}_{file_name.replace('.edf','')}.npz"
        out_path = os.path.join(out_patient_dir, out_file)

        np.savez_compressed(
            out_path,
            X=X,
            y=y,
            sfreq=np.int32(SFREQ),
            window_size_sec=np.float32(WINDOW_SIZE),
            step_size_sec=np.float32(STEP_SIZE),
            preictal_window_sec=np.float32(PREICTAL_WINDOW_SEC),
            target_n_channels=np.int32(TARGET_N_CHANNELS),
            excluded_ictal_windows=np.int8(1 if EXCLUDE_ICTAL_WINDOWS else 0),
        )

        print(f"Saved {out_file} | windows: {len(y)} | preictal: {int(y.sum())}")

    except Exception as e:
        print(f"Error processing {file_name}: {e}")

    finally:
        if raw is not None:
            del raw
        if data is not None:
            del data
        gc.collect()


# ---------------- MAIN LOOP ---------------- #

patients = sorted(os.listdir(DATA_DIR))
#patients = ["chb08"]

for patient in patients:
    patient_path = os.path.join(DATA_DIR, patient)
    if not os.path.isdir(patient_path):
        continue

    print(f"\n===== Patient {patient} =====")

    for file in sorted(os.listdir(patient_path)):
        if file.endswith(".edf"):
            process_edf(patient, os.path.join(patient_path, file), annotations_by_file)

print("\nPreprocessing completed successfully.")
