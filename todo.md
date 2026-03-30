# Project TODO - EEG Seizure Prediction using Federated Learning

## ✅ Phase 1: Dataset Setup (COMPLETED)
- [x] Download CHB-MIT dataset
- [x] Organize raw EEG data into `raw_data/`
- [x] Maintain patient-wise folder structure
- [x] Store metadata (seizure timings) in `metadata/`

---

## ✅ Phase 2: Data Preprocessing (COMPLETED)
- [x] Load EDF files
- [x] Extract EEG signals
- [x] Align signals with metadata (seizure timings)
- [x] Segment EEG into fixed-size windows
- [x] Generate labeled data (preictal / interictal)
- [x] Save processed data into `processed_data/`

### 🔄 Minor Improvements (Optional / In-progress)
- [ ] Apply bandpass filtering (if not done)
- [x] Normalize signals (per-window z-score)
- [ ] Handle class imbalance (oversampling / undersampling)

---

## ✅ Phase 3: Local Model - TCN (COMPLETED)
- [x] Implement TCN model in PyTorch
- [x] Define input shape (channels × time)
- [x] Set loss function (Binary Cross Entropy)
- [x] Train model on single patient data
- [x] Validate model output

---

## ✅ Phase 4: Attention Mechanism (COMPLETED)
- [x] Add attention layer on top of TCN
- [x] Compute temporal importance weights
- [x] Visualize attention outputs

---

## ✅ Phase 5: Graph Construction (COMPLETED)
- [x] Define (implicit) EEG electrode layout via channel indices
- [x] Construct adjacency matrix (correlation-based)
- [x] Compute channel correlations
- [x] Generate graph node features (for later GCN integration)

---

## ⏳ Phase 6: GCN Integration (PENDING)
- [ ] Implement GCN layer
- [ ] Combine GCN with TCN
- [ ] Train hybrid model locally

---

## ⏳ Phase 7: Federated Learning Setup (PENDING - CRITICAL)
- [ ] Treat each patient as a client
- [ ] Split processed_data per client
- [ ] Initialize global model
- [ ] Define communication rounds

---

## ⏳ Phase 8: Federated Training (PENDING)
- [ ] Train local models on each client
- [ ] Send model weights to server
- [ ] Implement FedAvg aggregation
- [ ] Update global model
- [ ] Repeat training rounds

---

## ⏳ Phase 9: Global Model (PENDING)
- [ ] Integrate GCN + TCN + Attention
- [ ] Train aggregated model
- [ ] Distribute global model to clients

---

## ⏳ Phase 10: Evaluation (PENDING)
- [ ] Evaluate local model performance
- [ ] Evaluate global model performance
- [ ] Compare results
- [ ] Calculate:
  - Accuracy
  - Sensitivity
  - Specificity
  - F1-score

---

## ⏳ Phase 11: Explainability (XAI) (PENDING)
- [ ] Extract attention weights
- [ ] Identify important time windows
- [ ] Identify important EEG channels
- [ ] Generate visualization maps

---

## ⏳ Phase 12: Optimization (PENDING)
- [ ] Reduce model complexity
- [ ] Improve training efficiency
- [ ] Tune hyperparameters

---

## 🔄 Phase 13: Finalization (IN PROGRESS)
- [x] Prepare PPT
- [x] Define architecture clearly
- [ ] Add experimental results (after execution)
- [ ] Document implementation details
- [ ] Prepare demo (if required)

---

# 📊 Overall Progress Summary

- Dataset Setup: ✅ 100%
- Preprocessing: ✅ ~85–90%
- Local Model (TCN): ✅ 100%
- Federated Learning: ❌ 0%
- GCN: ❌ 0%
- Attention: 🔄 10–20%
- Evaluation & XAI: ❌ 0%

---

# 🎯 Immediate Next Steps (MOST IMPORTANT)

1. Implement basic Federated Learning (FedAvg)
2. Run multi-client training using processed_data
3. Generate at least basic results (accuracy/loss)
4. (Optional) Add simple attention for explanation
