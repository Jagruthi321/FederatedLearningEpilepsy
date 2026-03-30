# Federated Learning for EEG-Based Epileptic Seizure Prediction

## Overview

This project implements a **privacy-preserving federated learning framework** for epileptic seizure prediction using EEG data.

Instead of sharing raw EEG signals, each client (patient/hospital) trains locally and shares only model updates. The system combines:

* Temporal Convolutional Networks (TCN)
* Attention mechanism (for explainability)
* Graph-based features (channel relationships)

---

## Project Structure

```
Epilepsy_Federated_Learning/
├── data/
│   ├── raw/                # Place downloaded EEG files here
│   ├── processed/          # Auto-generated windowed data
│   ├── processed_merged/   # (optional, not used in Git)
│   └── metadata/           # Seizure annotations (already included)
├── notebooks/              # Step-by-step experimentation
├── scripts/                # Main pipeline scripts
├── saved_models/           # Model checkpoints & attention plots
├── spec.md                 # Project specification
├── todo.md                 # Progress tracking
└── README.md
```

---

## Dataset Setup

### Dataset

We use the **CHB-MIT EEG Dataset**.

Download from:
https://physionet.org/content/chbmit/1.0.0/

---

### Patients Used (IMPORTANT)

Use these patients (same as project):

```
chb01, chb02, chb03, chb04, chb05,
chb06, chb08, chb09, chb10, chb11, chb12
```

---

### Folder Setup

After downloading, place files like:

```
data/raw/chb01/
data/raw/chb02/
...
data/raw/chb12/
```

Each folder should contain `.edf` files.

---

## Setup Instructions

### 1. Clone Repo

```
git clone https://github.com/Jagruthi321/FederatedLearningEpilepsy.git
cd FederatedLearningEpilepsy
```

---

### 2. Create Environment

```
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

---

### 3. Install Dependencies

```
pip install -r requirements.txt
```

(If requirements.txt not present, install manually:)

```
pip install numpy torch mne matplotlib scipy
```

---

## How to Run (Step-by-Step)

### Step 1: Preprocessing (Phase 2)

Convert raw EEG → windowed NPZ files

```
python scripts/preprocess_and_label_eeg.py
```

Output:

```
data/processed/<client>/*.npz
```

---

### Step 2: Train Local Model (Phase 3)

Train attention-based model for one patient

```
python scripts/train_local.py --client chb05
```

Output:

```
saved_models/chb05_local.pth
```

---

### Step 3: Attention Visualization (Phase 4)

Visualize important time segments

```
python scripts/visualize_attention.py \
    --client chb05 \
    --checkpoint saved_models/chb05_local.pth
```

Output:

```
saved_models/attention_chb05.png
```

---

### Step 4: Graph Construction (Phase 5)

Build EEG channel graph

```
python scripts/compute_graph_from_processed_data.py \
    --clients chb05 \
    --top_k 5
```

Outputs:

```
data/processed/chb05/adjacency.npy
data/processed/chb05/node_features.npy
```

---

### Step 5: Federated Training (Phase 6)

Train global model across clients

```
python scripts/train_federated.py
```

---

## Key Features

* Privacy-preserving training (no raw data sharing)
* Attention mechanism for explainability
* Graph-based EEG representation
* Multi-patient learning (federated setup)

---

## Notes

* Raw EEG data is NOT included due to size & privacy.
* Always download dataset separately.
* Ensure folder structure is correct before running scripts.

---

## For Contributors (Your Friend)

To start working:

1. Clone repo
2. Download dataset
3. Run preprocessing
4. Pick one module:

   * Model training
   * Graph construction
   * Visualization

---

## Outputs Summary

| Step          | Output       |
| ------------- | ------------ |
| Preprocessing | NPZ files    |
| Training      | `.pth` model |
| Attention     | `.png` plot  |
| Graph         | `.npy` files |

---

## Future Work

* Global GCN-based federated model
* Real-time seizure prediction
* Deployment as mobile/web application

---

## Author

Jagruthi Reddy
