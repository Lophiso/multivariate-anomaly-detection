# Legacy Experiment Record

This document preserves the exact historical evidence recovered from the repository's git history and saved notebook outputs prior to the `research-artifact-v2` refactor. **All numbers below are legacy, unverified outputs—not newly reproduced results.**

## Repository Baseline

- **Upstream repository:** `https://github.com/Lophiso/autoencoder-anomaly-detection.git`
- **Base commit before `research-artifact-v2`:** `9bd222b9506710a874139871a8ed94804306de33` ("Refactor repository into modular reproducible anomaly pipeline", 2026-04-11)
- **Dataset-bearing historical commit:** `6aefcacb8cda94e65bdf0d37ccb7d51b239bca7c` ("Updated all files for autoencoder anomaly detection project", 2025-07-17)
- **Initial upload branch commit:** `d5fffb44b2a42e5ed405b0bc2476517fdcacbdf7` (`origin/copy_main`, 2025-07-14)
- **Historical Windows path referenced in notebooks:** `C:\MLCourse\My_Exercises\Autonomous System\Data\`

## Recovered vs. Missing Historical Artifacts

| Artifact | Historical path / commit | Status | Details |
| :--- | :--- | :--- | :--- |
| `filtered_sensor_data.csv` | `6aefcac:data/filtered_sensor_data.csv` (removed from `HEAD` in `9bd222b`) | **Recovered (unlabeled)** | 4,894 rows, 16 columns (`timestamp` + 15 numeric features), no `label` column. SHA-256: `3026b15e4c1129e530909b64d945a57827fa9cfff76227d73f5eb527c7aa681d`. |
| `lstm_autoencoder.pth` | `6aefcac:model/lstm_autoencoder.pth` (108,268 bytes); `d5fffb4:lstm_autoencoder.pth` (90,860 bytes) | Present in git history only | Not loaded as evidence for new claims; two different checkpoint sizes exist across commits. |
| `sample_sensor.csv` | `d5fffb4:sample_sensor.csv` | Present in git history only | 10-row synthetic example with a single injected spike on row 9 (`acc_x=1000`). |
| `filtered_sensor_data_with_labels.csv` | Referenced only in `test.ipynb` / `03_Evaluation_Exploration.ipynb` | **Missing** | Not present in repository or git history. Historical supervised metrics **cannot be reproduced**. |

## Observable Dataset Characteristics (`filtered_sensor_data.csv`)

Verified directly from the recovered unlabeled CSV extracted from `6aefcac`:

- **Shape:** 4,894 observations × 16 columns (`timestamp` + 15 sensor features)
- **Time range:** `1501822123.031318` to `1501822150.302952` (duration ≈ `27.2716 s`, Unix epoch corresponding to August 2017)
- **Sampling interval (`Δt`):** min `0.001448 s`, mean `0.005574 s` (~179 Hz average), max `0.048047 s` — **irregularly sampled**, strictly monotonic (`0` non-monotonic steps, `0` duplicate timestamps)
- **Data quality:** `0` missing values, `0` non-finite values, `0` duplicate rows
- **Columns:**
  - `timestamp`
  - `imu_angular_velocity.{x,y,z}`
  - `imu_linear_acceleration.{x,y,z}`
  - `gps_latitude`, `gps_longitude`, `gps_altitude` (range: lat `42.305970–42.306339`, lon `-83.244833 to -83.243217`, alt `155.519600–156.931339`)
  - `pose_pose.position.{x,y,z}`
  - `vel_vector.{x,y,z}`
- **Unverified provenance:** Exact original source dataset, collection vehicle/simulator, coordinate frame, physical units, filtering pipeline, labeling criteria, and redistribution license are **not documented** in the repository.

## Saved Historical Notebook Outputs

### 1. Preprocessing (`6aefcac:notebooks/preprocess.ipynb`)
- Loaded shape: `(4894, 16)`
- Windowed shape (`window_size=50`, `step_size=25`): `(194, 50, 15)`
- Normalization: `MinMaxScaler` fit on the entire dataset before windowing.

### 2. Training (`6aefcac:notebooks/train.ipynb`)
- Architecture: 1-layer `LSTMAutoencoder` (`embedding_dim=64`), MSE loss, Adam (`lr=1e-3`), `batch_size=32`, `30` epochs.
- Cell 0 printed training MSE loss falling from `0.2455` (epoch 1) to `0.0043` (epoch 29) and `0.0062` (epoch 30).
- **Discrepancy noted:** Cell 1 of `train.ipynb` (and `02_Training_Exploration.ipynb`) contains a *hardcoded* Python list `losses = [0.2510, 0.1741, ..., 0.0103]` that does **not** match cell 0's printed output (`0.2455, 0.1633, ..., 0.0062`). Neither run logged validation loss.

### 3. Evaluation (`6aefcac:notebooks/test.ipynb`)
- Cell 0 (unlabeled 95th percentile on the same data): threshold `0.012078`, flagged 10 of 194 windows: `[61, 140, 141, 142, 143, 144, 145, 146, 192, 193]`.
- Cell 1 (using missing `filtered_sensor_data_with_labels.csv`):
  - Best threshold from ROC (Youden's J on the test/evaluation set itself): `0.02893`
  - Confusion matrix `[[TN, FP], [FN, TP]]`: `[[7, 8], [42, 137]]`
  - Reported precision: `0.945`
  - Reported recall: `0.765`
  - Reported F1-score: `0.846`
  - Reported ROC-AUC: `0.561`
- **Class imbalance / trivial baseline check:** `179 / 194` (92.3%) windows were positive under any-anomaly labeling. A trivial always-anomalous classifier achieves:
  - Precision = `179 / 194 ≈ 0.923`
  - Recall = `1.000`
  - F1 = `2 * 179 / (179 + 194) = 358 / 373 ≈ 0.960` — **higher than the legacy LSTM AE's reported F1 of 0.846**.
  - ROC-AUC = `0.500` (chance), compared to legacy `0.561` (barely above chance).

## Reconciliation with README and Profile Claims

| Previous README / code claim | Actual finding |
| :--- | :--- |
| Example `ROC-AUC: 0.91`, `F1: 0.84` in `README.md` | Illustrative placeholder only. Actual legacy notebook output reported `ROC-AUC: 0.561`, `F1: 0.846`. |
| "Autonomous systems" sensor telemetry | Column names (`imu_*`, `gps_*`, `pose_pose.position.*`, `vel_vector.*`) suggest vehicle/robotics telemetry, but exact dataset provenance is unverified. |
| "End-to-end anomaly detection pipeline" / modular notebooks | Original notebooks hardcode Windows paths (`C:\MLCourse\...`) and do not import from `src/`; they do not execute as-is. |
| `src/src_llm_anomaly_explainer_Version1.py` | Standalone prototype with broken import (`from preprocessing import ...`), simulated reconstruction errors (does not load the LSTM AE), and optional OpenAI API dependency. Isolated as experimental. |
| "Production" / "real-time" wording | No real-time latency or deployment benchmarking exists; evaluation is strictly offline. |
| MIT License | Code is MIT-licensed (`LICENSE`, Copyright 2026 Lophiso). Underlying dataset license is **unknown**. |
