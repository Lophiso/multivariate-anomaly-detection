# Results Interpretation & Release Audit

## 1. Synthetic Labeled Benchmark (Verification Only — NOT Real Telemetry)

Source artifacts: `results/synthetic_benchmark/` (`manifest.json`, `metrics_summary.csv`, `metrics_summary.json`, `window_scores.csv`).
Window size `W=50`, stride `S=25`; chronological `60/20/20` split (`71` train, `23` val, `23` test windows; test window prevalence `13/23 = 0.5652`); threshold calibrated exclusively on normal validation windows (`95th percentile`).
Seeds for learned/stochastic methods: `[42, 43, 44, 45, 46]`. Reported `±` values are **seed variability (SD across 5 seeds)**, not generalization confidence intervals.

| Model | AUROC | AP | Precision | Recall | F1 | Specificity | Balanced Acc. | FP | Event Det. Rate | Mean Delay (samples) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Always Normal | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 | 0.0 ± 0.0 | 0.000 ± 0.000 | N/A | 0.000 |
| Always Anomalous | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.565 ± 0.000 | 1.000 ± 0.000 | 0.722 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 10.0 ± 0.0 | 1.000 ± 0.000 | 12.3 ± 0.0 | 0.000 |
| Z-score L2 | 0.992 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 0.923 ± 0.000 | 0.960 ± 0.000 | 1.000 ± 0.000 | 0.962 ± 0.000 | 0.0 ± 0.0 | 1.000 ± 0.000 | 20.7 ± 0.0 | 0.000 |
| PCA Reconstruction | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0 ± 0.0 | 1.000 ± 0.000 | 12.3 ± 0.0 | 0.003 |
| Isolation Forest | 0.928 ± 0.037 | 0.954 ± 0.021 | 0.945 ± 0.050 | 0.769 ± 0.054 | 0.847 ± 0.040 | 0.940 ± 0.055 | 0.855 ± 0.039 | 0.6 ± 0.5 | 1.000 ± 0.000 | 29.0 ± 5.9 | 0.118 ± 0.011 |
| **LSTM Autoencoder** | **0.988 ± 0.004** | **0.992 ± 0.003** | **1.000 ± 0.000** | **0.923 ± 0.000** | **0.960 ± 0.000** | **1.000 ± 0.000** | **0.962 ± 0.000** | **0.0 ± 0.0** | **1.000 ± 0.000** | **20.7 ± 0.0** | **0.411 ± 0.073** |

**Key takeaway:** Under this clean synthetic benchmark, the LSTM autoencoder detects all 3 injected episodes with zero false positives and low seed variance, verifying that the refactored pipeline works end-to-end. However, simple classical baselines (`pca_recon` and `zscore_l2`) match or outperform the LSTM autoencoder at a fraction of the compute cost.

## 2. Recovered Unlabeled Telemetry (`filtered_sensor_data.csv`)

Source artifacts: `results/recovered_telemetry/` (`manifest.json`, `metrics_summary.csv`, `metrics_summary.json`, `window_scores.csv`).
Because `filtered_sensor_data_with_labels.csv` is **missing**, no supervised metrics (AUROC, AP, F1, confusion matrix) can be computed honestly.

| Model | Test Score Mean ± SD | Test Score p95 ± SD | Flagged Rate (val 95th pct th) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Z-score L2 | 12.8906 ± 0.0000 | 17.2153 ± 0.0000 | 0.5263 ± 0.0000 | 0.0004 |
| PCA Reconstruction | 0.3121 ± 0.0000 | 0.6411 ± 0.0000 | 1.0000 ± 0.0000 | 0.0099 |
| Isolation Forest | 0.1026 ± 0.0075 | 0.1216 ± 0.0065 | 0.0000 ± 0.0000 | 0.1246 ± 0.0111 |
| **LSTM Autoencoder** | **0.5225 ± 0.0179** | **0.8583 ± 0.0564** | **0.9947 ± 0.0118** | **0.7461 ± 0.0649** |

**Key diagnostic finding (non-stationarity):** Once full-dataset normalization leakage is removed and `MinMaxScaler` is fit **strictly on the first 60% of the recording**, monotonic drift in position, GPS coordinates, and velocity causes test observations to extrapolate far outside `[0, 1]`. Consequently, reconstruction-error models (`lstm_ae`: 99.5% flagged, `pca_recon`: 100% flagged) saturate above the validation-calibrated threshold on nearly every test window (see `docs/figures/fig4_anomaly_score_timelines.png`). Evaluating raw absolute position/velocity under chronological splits without stationarization (e.g., differencing) or multiple independent recordings is therefore scientifically invalid for anomaly detection.

## 3. Release Audit & Reproducibility Targets

Assessed qualitatively against the [NeurIPS Paper Checklist / Code Submission Policy](https://neurips.cc/public/guides/PaperChecklist) and [ACM Artifact Review criteria](https://sigir.org/general-information/acm-sigir-artifact-badging/) as engineering quality targets (**not** awarded badges or certifications):

- [x] Deterministic seeding (`[42..46]`), pinned versions in run manifests, CPU-compatible defaults.
- [x] Split-before-windowing disjointness assertions, train-only scaler fitting, validation-only threshold calibration.
- [x] Automated unit & integration tests (`pytest`) and GitHub Actions CPU smoke CI.
- [x] Every figure generated programmatically from saved data/logs (`scripts/generate_figures.py`).
- [x] Raw/unlicensed data excluded from `HEAD`; synthetic vs. real evidence strictly separated.
- [x] Negative findings and limitations documented transparently (legacy F1 vs. trivial baseline, missing labeled CSV, non-stationarity shift).
- [ ] **Blocked:** Exact original supervised dataset (`filtered_sensor_data_with_labels.csv`) and dataset license/provenance are missing; owner input required to reproduce or replace with a licensed public dataset.
