# Privacy-Preserving Federated Learning for EEG-Based Seizure Prediction

## 1. Overview
This project aims to build a privacy-preserving seizure prediction system using EEG data collected from multiple patients across different hospitals. The system leverages Federated Learning (FL) to enable collaborative model training without sharing raw EEG data.

The architecture combines:
- Temporal Convolutional Networks (TCN)
- Graph Convolutional Networks (GCN)
- Attention Mechanisms
- Federated Averaging (FedAvg)

---

## 2. Dataset Information

### 2.1 Dataset Used
- CHB-MIT Scalp EEG Dataset
- Source: PhysioNet

### 2.2 Dataset Characteristics
- Number of patients: 23 (approx)
- Sampling rate: 256 Hz
- Channels: 23 EEG electrodes (varies slightly per patient)
- File format: `.edf` (European Data Format)
- Annotations: Seizure start and end times

### 2.3 Data Structure
Each patient folder contains:
- Multiple EDF files (continuous EEG recordings)
- Seizure annotation text files

Example:

chb01/
chb01_01.edf
chb01_02.edf
chb01-summary.txt


### 2.4 Data Challenges
- Inter-patient variability
- Noise and artifacts
- Class imbalance (few seizure segments)
- Different recording lengths

---

## 3. Problem Definition

### Objective
Predict pre-seizure (preictal) states from EEG signals.

### Classification Task
Binary classification:
- 0 → Non-seizure (interictal)
- 1 → Pre-seizure (preictal)

---

## 4. System Architecture

### 4.1 Federated Setup
- Each patient = one local client
- Central server aggregates models
- No raw data sharing

### 4.2 Pipeline

#### Step 1: Local Processing
- Load EEG data
- Bandpass filtering (optional)
- Window segmentation (e.g., 5–10 sec windows)
- Label assignment

#### Step 2: Feature Representation
- Convert EEG channels into graph:
  - Nodes → electrodes
  - Edges → correlation/spatial distance
- Generate adjacency matrix

#### Step 3: Local Model
Model components:
- TCN → temporal feature extraction
- Attention → highlight important time steps
- Optional lightweight GCN (local)

#### Step 4: Federated Training
- Train local model
- Send weights to server
- Server aggregates using FedAvg
- Broadcast global model

#### Step 5: Global Model
- GCN → spatial relationships
- TCN → temporal patterns
- Attention → interpretability

---

## 5. Model Design

### 5.1 TCN
- Dilated causal convolutions
- Captures long-term temporal dependencies

### 5.2 GCN
- Input: Graph (adjacency matrix + node features)
- Learns inter-channel relationships

### 5.3 Attention Layer
- Temporal attention
- Assigns importance scores to time windows

---

## 6. Federated Learning Strategy

### Algorithm: FedAvg
1. Initialize global model
2. Send to all clients
3. Each client:
   - Train locally
   - Send weights
4. Server:
   - Aggregate weights
   - Update global model
5. Repeat

### Privacy
- Only model weights shared
- No raw EEG data transfer

---

## 7. Training Details

### Input Shape
- (Batch, Channels, Time)

### Loss Function
- Binary Cross Entropy

### Optimizer
- Adam

### Evaluation Metrics
- Accuracy
- Sensitivity (Recall)
- Specificity
- F1-score

---

## 8. Explainability (XAI)

### Methods
- Attention weights visualization
- Channel importance via GCN

### Output
- Temporal importance map
- Electrode importance map

---

## 9. Implementation Plan

### Phase 1: Data Preparation
- Load EDF files
- Extract signals
- Segment into windows
- Label data

### Phase 2: Local Model
- Implement TCN
- Add attention layer
- Train on single patient

### Phase 3: Graph Construction
- Build adjacency matrix
- Integrate GCN

### Phase 4: Federated Learning
- Simulate multiple clients
- Implement FedAvg

### Phase 5: Global Model
- Combine GCN + TCN + Attention

### Phase 6: Evaluation
- Compare local vs global
- Analyze performance

---

## 10. Future Improvements
- Use GCN in global model fully (currently costly)
- Add differential privacy
- Real-time deployment
- Multi-modal data integration