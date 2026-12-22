# Synthetic Verification Results

Source artifacts: `results/synthetic_benchmark/` (`manifest.json`, `metrics_summary.csv`, `metrics_summary.json`, `window_scores.csv`).

These results verify the refactored training, baseline, thresholding, and evaluation pipeline on a deterministic synthetic dataset. **They do not represent real autonomous-system telemetry performance.**

## Setup

- Dataset: `data/raw/synthetic_telemetry.csv` (3,000 rows, 6 features, generator seed `202604`)
- Split: chronological `60% / 20% / 20%` (`71` train, `23` val, `23` test windows; `W=50, S=25`)
- Window prevalence: train `0.000`, val `0.391` (`9/23`), test `0.565` (`13/23`)
- Threshold: 95th percentile of normal validation windows, locked before test
- Seeds: `[42, 43, 44, 45, 46]` (`±` denotes SD across seeds, not generalization uncertainty)

## Test Metrics

| Model | AUROC | AP | Precision | Recall | F1 | Specificity | Balanced Acc. | FP | Event Det. Rate | Mean Delay (samples) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Always Normal | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 | 0.0 ± 0.0 | 0.000 ± 0.000 | N/A | 0.000 |
| Always Anomalous | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.565 ± 0.000 | 1.000 ± 0.000 | 0.722 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 10.0 ± 0.0 | 1.000 ± 0.000 | 12.3 ± 0.0 | 0.000 |
| Z-score L2 | 0.992 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 0.923 ± 0.000 | 0.960 ± 0.000 | 1.000 ± 0.000 | 0.962 ± 0.000 | 0.0 ± 0.0 | 1.000 ± 0.000 | 20.7 ± 0.0 | 0.000 |
| PCA Reconstruction | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0 ± 0.0 | 1.000 ± 0.000 | 12.3 ± 0.0 | 0.003 |
| Isolation Forest | 0.928 ± 0.037 | 0.954 ± 0.021 | 0.945 ± 0.050 | 0.769 ± 0.054 | 0.847 ± 0.040 | 0.940 ± 0.055 | 0.855 ± 0.039 | 0.6 ± 0.5 | 1.000 ± 0.000 | 29.0 ± 5.9 | 0.118 ± 0.011 |
| **LSTM Autoencoder** | **0.988 ± 0.004** | **0.992 ± 0.003** | **1.000 ± 0.000** | **0.923 ± 0.000** | **0.960 ± 0.000** | **1.000 ± 0.000** | **0.962 ± 0.000** | **0.0 ± 0.0** | **1.000 ± 0.000** | **20.7 ± 0.0** | **0.411 ± 0.073** |

## Summary

On this controlled synthetic testbed, the LSTM autoencoder detects all 3 injected anomaly episodes with zero false positives and low variance across seeds. Simpler baselines (`pca_recon` and `zscore_l2`) achieve comparable or higher scores at substantially lower computational cost.

## Historical Telemetry Release Note

Because redistribution rights for the historical course telemetry file (`filtered_sensor_data.csv`, present in earlier Git history at commit `6aefcac`) are unverified, its traces and derived outputs are omitted from the current public-facing tree. Removing files from the current tree does **not** remove them from prior Git history.
