import os
import csv
import re

from pathlib import Path


def _resolve_path(preferred: str, fallback: str) -> str:
    return preferred if Path(preferred).exists() else fallback


RAW_DATA_DIR = _resolve_path("raw_data", "data/raw")
OUTPUT_CSV = _resolve_path(
    "metadata/seizure_annotations.csv", "data/metadata/seizure_annotations.csv"
)

seizure_data = []

for patient_folder in sorted(os.listdir(RAW_DATA_DIR)):
    if not patient_folder.startswith("chb"):
        continue

    patient_path = os.path.join(RAW_DATA_DIR, patient_folder)

    summary_files = [f for f in os.listdir(patient_path) if "summary" in f.lower()]
    if not summary_files:
        continue

    summary_path = os.path.join(patient_path, summary_files[0])

    with open(summary_path, "r") as f:
        lines = f.readlines()

    current_file = None
    pending_start = None

    for line in lines:
        line = line.strip()

        # Detect file name
        if line.startswith("File Name:"):
            current_file = line.split(":")[1].strip()

        # Detect ANY seizure start time (Seizure Start OR Seizure 1 Start, etc.)
        if "Seizure" in line and "Start Time" in line:
            pending_start = int(re.findall(r"\d+", line)[-1])

        # Detect ANY seizure end time
        if "Seizure" in line and "End Time" in line and pending_start is not None:
            end_time = int(re.findall(r"\d+", line)[-1])

            seizure_data.append([
                patient_folder,
                current_file,
                pending_start,
                end_time
            ])

            pending_start = None  # reset for next seizure

# Write CSV
Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_CSV, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["patient_id", "file_name", "seizure_start_sec", "seizure_end_sec"])
    writer.writerows(seizure_data)

print(f"Seizure annotations saved to {OUTPUT_CSV}")
print(f"Total seizure events: {len(seizure_data)}")
