# Evaluation Protocol

This document summarizes the evaluation methodology used in the modernized pipeline (`research-artifact-v2`) to eliminate data leakage and ensure fair baseline comparison. It is a retrospective engineering documentation of the refactored code, not a preregistered study.

## Research Questions

1. **RQ1 (Pipeline Integrity):** Does the refactored pipeline eliminate train/val/test leakage (scaler fitting, window overlap, threshold calibration) and accurately detect anomalies on a controlled, deterministic synthetic benchmark with known ground truth?
2. **RQ2 (Model vs. Baselines):** Under identical chronological splits, train-only normalization, and validation-calibrated thresholds, how does the primary LSTM autoencoder compare against trivial baselines (always-normal, always-anomalous), a simple statistical score (Z-score / standardized L2 norm), PCA reconstruction error, and Isolation Forest?
3. **RQ3 (Unlabeled Recovered Telemetry Behavior):** On the recovered 4,894-row unlabeled telemetry file (`filtered_sensor_data.csv`), how do training/validation reconstruction losses and anomaly score distributions evolve chronologically, and where do the models disagree?

## Independent Observational Units

- **Recovered telemetry (`filtered_sensor_data.csv`):** Contains **one** contiguous ~27.27 s recording (`4,894` observations, no recording ID, no labels). Therefore, **independent recordings = 1**. Chronological partitioning avoids window-overlap leakage, but consecutive samples and overlapping windows remain temporally autocorrelated. We explicitly do **not** treat overlapping windows as i.i.d. samples for confidence intervals or significance claims.
- **Synthetic labeled benchmark (`data/raw/synthetic_telemetry.csv`):** Generated deterministically (generator seed `202604`) to contain contiguous normal and injected anomaly episodes across chronological `train` (normal-only), `val`, and `test` partitions with known ground truth.

## Partitioning & Windowing Rules

1. **Split before windowing:** Contiguous partitions are created by timestamp/row order (`train` / `val` / `test`). No underlying observation index may appear in more than one partition.
2. **Disjointness assertions:** A split manifest stores row ranges, partition checksums, and SHA-256 hash; tests assert strict disjointness of underlying observation indices.
3. **No artificial concatenation:** When `train_on_normal_only=True` on labeled data, windows are only constructed over contiguous normal runs (`label == normal_label`). Gaps caused by anomalies are never bridged.
4. **Window definition & labeling:** Sliding windows of length `W=50`, stride `S=25` (matching legacy configuration). Window label uses **any-anomaly semantics**: `y_window = max(y_t for t in window)`. Resulting prevalence is always reported alongside metrics.

## Preprocessing & Feature Handling

- Validate schema, timestamp monotonicity, duplicates, missing values, and non-finite values.
- Exclude `timestamp` (and `label`, plus any `recording_id`/`group` column) from model input features; persist exact feature column order.
- Fit `MinMaxScaler` (default, matching legacy) or `StandardScaler` **only on eligible training rows**; save scaler parameters (`min_`/`scale_` or `mean_`/`scale_`) and apply without refitting to validation and test.

## Models & Fair Comparison

1. **Primary method — LSTM Autoencoder (`LSTMAutoencoder`):** Retains the original single-layer encoder/decoder architecture (`embedding_dim=64`, MSE loss, Adam `lr=1e-3`, `batch_size=32`, `epochs=30` on recovered telemetry / configured epochs on synthetic). Checkpoints use `weights_only=True` on load.
2. **Trivial baselines:** Always-normal (`pred = 0`) and always-anomalous (`pred = 1`), establishing prevalence-aware F1/precision/recall/balanced-accuracy floors.
3. **Statistical baseline (`zscore_l2`):** Mean squared standardized deviation of the window using **train-only** feature mean and standard deviation.
4. **PCA reconstruction (`pca_recon`):** Fit `PCA` (retaining 95% variance or configured `n_components`, max `n_features`) on flattened training windows (or training rows) and score test windows by MSE reconstruction error.
5. **Isolation Forest (`isolation_forest`):** Fit `IsolationForest` on flattened training windows (or training rows) using fixed seed; negate `decision_function` so higher scores indicate greater anomaly likelihood.

## Threshold Calibration

- Thresholds are calibrated **exclusively on the validation partition**:
  - `val_percentile`: configurable percentile (default `95.0`) of validation scores (normal validation windows if labels exist, otherwise all validation windows when unlabeled).
  - `val_youden`: threshold maximizing Youden's `J = TPR - FPR` on a **labeled validation** partition (never test).
- Decision rule: `pred = (score >= threshold)` aligned with `roc_curve` threshold convention.
- Threshold is locked before scoring `test`. Single-class or unlabeled splits return `None` for undefined metrics rather than raising or fabricating values.

## Evaluation Metrics

- **Threshold-independent:** `auroc`, `average_precision` (labeled **AP**, distinct from trapezoidal PR-AUC).
- **Threshold-dependent:** `precision`, `recall`, `f1`, `specificity`, `balanced_accuracy`, `confusion_matrix` (`[[TN, FP], [FN, TP]]`), `false_positives`, `prevalence`, `num_windows`.
- **Event-level (when labeled anomaly episodes exist):** episode detection rate (an episode is detected if at least one window overlapping the episode is flagged) and mean detection delay in windows/samples from episode start.
- **Compute & determinism:** Run wall-clock time (s), offline throughput (windows/s), hardware metadata, library versions, and fixed seeds `[42, 43, 44, 45, 46]` for learned methods. Report mean ± SD across seeds and clearly distinguish **seed variability** from **generalization uncertainty**.

## Known Limitations

- The recovered telemetry dataset is unlabeled and represents a single 27.3 s recording with irregular sampling (`1.4–48.0 ms`).
- No statistical significance claims or confidence intervals are made over overlapping windows.
- All results are offline CPU measurements, not real-time deployment claims.
