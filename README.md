# Multivariate Time-Series Anomaly Detection with LSTM Autoencoders

A PyTorch-based multivariate time-series anomaly detection framework using LSTM autoencoders, reconstruction-error analysis, and statistical machine learning baselines.

This repository originated as an academic course project and has been modernized for clean software organization, reproducibility, and transparent documentation.

## Project Overview

Detecting anomalies in multivariate sensor streams is challenging when labeled failure examples are scarce or unavailable. This framework models normal temporal dynamics with a sequence-to-sequence LSTM autoencoder trained by minimizing mean squared reconstruction error (MSE). Windows whose reconstruction error exceeds a validation-calibrated threshold are flagged as anomalous.

To provide a fair, interpretable reference point, the codebase evaluates the LSTM autoencoder alongside three classical baselines—Z-score L2 deviation, PCA reconstruction error, and Isolation Forest—and two trivial prevalence baselines (always-normal and always-anomalous) under identical chronological partitions.

## Research Motivation

Traditional point-wise thresholding often misses temporal distortions such as gradual drift or correlated multi-sensor shifts. Sequence autoencoders address this by capturing temporal dependencies across sliding windows. In practice, however, sequence models are sensitive to preprocessing leakage, threshold selection, and class imbalance; modernizing this course project addresses those methodological details directly while keeping the architecture compact and CPU-compatible.

## Original Project Context

The original work was developed as an academic course exercise targeting multivariate autonomous-system sensor telemetry (IMU angular velocity and linear acceleration, GPS coordinates, pose position, and velocity vector). Historical notebooks in `notebooks/` preserve the original preprocessing, training, and evaluation workflow for provenance.

The original labeled CSV (`filtered_sensor_data_with_labels.csv`) is not present in the repository. Because redistribution rights for the underlying unlabeled telemetry file are unverified, raw and derived telemetry traces are omitted from the public-facing release tree; prior Git history retains the earlier project commits and is documented separately in [docs/legacy-experiment.md](docs/legacy-experiment.md).

## System Architecture

The modernized pipeline separates data validation, chronological partitioning, train-only normalization, model training, validation-only threshold calibration, and locked test evaluation.

![Pipeline and LSTM Autoencoder Architecture](docs/figures/fig1_pipeline_and_architecture.png)

Core components:

- **Validation & splitting (`src/data_loader.py`):** Checks schema, numeric types, missing/non-finite values, duplicates, and timestamp monotonicity. Splits chronologically (`60% / 20% / 20%`) before windowing and asserts strict disjointness.
- **Normalization (`src/data_loader.py`):** Fits `MinMaxScaler` (or `StandardScaler`) exclusively on eligible training rows, persists feature order and scaler parameters, and transforms validation/test without refitting.
- **Windowing (`src/data_loader.py`):** Creates sliding windows (`W=50`, stride `S=25`). When `train_on_normal_only=True`, windows are built only within contiguous normal segments without bridging anomalous gaps.
- **Primary model (`src/model.py`):** Single-layer encoder–decoder `LSTMAutoencoder` with `embedding_dim=64`, MSE reconstruction loss, and Adam optimizer.
- **Baselines (`src/baselines.py`):** `ZScoreL2Baseline`, `PCAReconstructionBaseline` (95% variance), and `IsolationForestBaseline` (200 trees).
- **Calibration & metrics (`src/metrics.py`):** Calibrates thresholds exclusively on validation (`score >= threshold`) and reports AUROC, average precision (AP), precision, recall, F1, specificity, balanced accuracy, confusion matrix, prevalence, false positives, and episode-level detection rate and delay.

## Dataset Characteristics

Two distinct data contexts appear in the project documentation:

1. **Historical course telemetry (unreleased in current tree):** An unlabeled 4,894-row, 16-column multivariate sensor recording (`timestamp` + 15 numeric channels, duration ≈ 27.27 s, irregular sampling interval `1.45–48.05 ms`). Provenance and redistribution license are unverified.
2. **Deterministic synthetic verification benchmark (`src/synthetic.py`):** A locally generated 3,000-row, 6-feature labeled time series (`seed=202604`, uniform `Δt=0.05 s`) containing normal harmonic dynamics in training and injected anomaly episodes (spikes, linear drift, variance bursts) in validation (2 episodes, window prevalence `9/23 = 0.391`) and test (3 episodes, window prevalence `13/23 = 0.565`).

See [docs/data-card.md](docs/data-card.md) for checksums and schemas.

## Data Preprocessing & Anomaly Detection Methodology

1. Exclude metadata columns (`timestamp`, `label`) from model inputs while preserving chronological order.
2. Partition the series into contiguous `train`, `val`, and `test` slices before constructing windows.
3. Fit the scaler on eligible training observations only; transform `val` and `test` using the saved parameters.
4. Train the LSTM autoencoder to minimize window-level MSE:
   `score(X) = mean((X - X_hat)^2)` across timesteps and features.
5. Calibrate the anomaly threshold on the validation partition (default: 95th percentile of normal validation window scores) and lock it before scoring the test partition.
6. Flag windows satisfying `score >= threshold` as anomalous.

## Experimental Configuration

Default benchmark settings (`configs/synthetic_benchmark.json`):

| Parameter | Value |
| :--- | :--- |
| Split fractions (`train / val / test`) | `0.60 / 0.20 / 0.20` (chronological) |
| Normalization | `MinMaxScaler` (train-only) |
| Window size / stride | `50 / 25` |
| LSTM hidden / embedding dim | `64` (1 encoder layer, 1 decoder layer) |
| Optimizer / learning rate | `Adam` / `0.002` |
| Batch size / epochs | `32` / `25` |
| Seeds | `[42, 43, 44, 45, 46]` |
| Threshold policy | 95th percentile of normal validation windows |
| Device | CPU |

## Original Recorded Results (Historical Course Experiment)

The following outputs are preserved verbatim from the original saved notebooks (`notebooks/`, commit `6aefcac`). They are **historical, unverified outputs**, not newly reproduced results:

- **Preprocessing:** `4,894` rows × `16` columns segmented into `194` overlapping windows of shape `(50, 15)`.
- **Training:** `30` epochs; cell 0 printed training MSE decreasing from `0.2455` (epoch 1) to `0.0062` (epoch 30). No validation loss was recorded.
- **Unlabeled 95th-percentile evaluation:** Threshold `0.012078`, flagging 10 of 194 windows.
- **Labeled evaluation (missing CSV):** Confusion matrix `[[7, 8], [42, 137]]`, precision `0.945`, recall `0.765`, F1 `0.846`, ROC-AUC `0.561` (using a Youden's J threshold of `0.02893` selected on the same evaluation set).

**Methodological limitations of the historical experiment:** Normalization was fit on the full dataset before windowing, evaluation did not use a separate held-out test partition, and the high positive window prevalence (`179/194 = 92.3%` under any-anomaly labeling) meant a trivial always-anomalous classifier would attain F1 ≈ `0.960`. Full details are documented in [docs/legacy-experiment.md](docs/legacy-experiment.md) and [docs/audit.md](docs/audit.md).

## Synthetic Pipeline Verification Results

To verify the refactored codebase end-to-end without relying on missing or unverified data, the framework is evaluated on the deterministic synthetic benchmark (`results/synthetic_benchmark/`). **These results verify software correctness and should not be interpreted as real autonomous-system detection performance.**

Values represent `mean ± SD` across seeds `[42, 43, 44, 45, 46]` (seed variability, not generalization confidence intervals). Test window prevalence is `13/23 = 0.565`.

| Model | AUROC | AP | Precision | Recall | F1 | Specificity | Balanced Acc. | FP | Event Det. Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Always Normal | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 | 0.0 | 0.000 |
| Always Anomalous | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.565 ± 0.000 | 1.000 ± 0.000 | 0.722 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 10.0 | 1.000 |
| Z-score L2 | 0.992 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 0.923 ± 0.000 | 0.960 ± 0.000 | 1.000 ± 0.000 | 0.962 ± 0.000 | 0.0 | 1.000 |
| PCA Reconstruction | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0 | 1.000 |
| Isolation Forest | 0.928 ± 0.037 | 0.954 ± 0.021 | 0.945 ± 0.050 | 0.769 ± 0.054 | 0.847 ± 0.040 | 0.940 ± 0.055 | 0.855 ± 0.039 | 0.6 | 1.000 |
| **LSTM Autoencoder** | **0.988 ± 0.004** | **0.992 ± 0.003** | **1.000 ± 0.000** | **0.923 ± 0.000** | **0.960 ± 0.000** | **1.000 ± 0.000** | **0.962 ± 0.000** | **0.0** | **1.000** |

## Scientific Figures

All figures are generated programmatically as SVG and 300 DPI PNG from saved synthetic verification artifacts via `python scripts/generate_figures.py`.

### Training and Validation Loss

![Training and Validation Loss](docs/figures/fig2_training_validation_loss.png)

### Reconstruction-Error Timeline and Thresholding

![Score Timeline and Threshold](docs/figures/fig3_score_timeline_and_threshold.png)

### ROC and Precision–Recall Curves

![ROC and Precision-Recall Curves](docs/figures/fig4_roc_pr_curves.png)

### Confusion Matrix, Score Distribution, and Baseline Comparison

![Confusion Matrix and Baseline Comparison](docs/figures/fig5_confusion_and_baselines.png)

## Installation and Reproducibility

Tested on Linux `x86_64` CPU with Python `3.12.3`, PyTorch `2.16.0+cpu`, NumPy `2.5.5`, Pandas `3.1.2`, scikit-learn `1.10.0`, and Matplotlib `3.11.2`. No GPU or external API keys are required.

```bash
git clone https://github.com/Lophiso/multivariate-anomaly-detection.git
cd multivariate-anomaly-detection

python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-core.txt pytest ruff

# Run linting, unit tests, and end-to-end smoke test
ruff check src scripts tests main.py --ignore E501
pytest -q
python scripts/smoke_test.py

# Regenerate the synthetic benchmark outputs and figures
python scripts/generate_synthetic.py --output data/raw/synthetic_telemetry.csv
python scripts/run_benchmark.py --config configs/synthetic_benchmark.json --output-dir results/synthetic_benchmark
python scripts/generate_figures.py
```

The root CLI (`python main.py --config configs/params.json`) remains supported for standalone train/evaluate runs once `data/raw/synthetic_telemetry.csv` has been generated. See [docs/reproducibility.md](docs/reproducibility.md) for the figure traceability table.

## Repository Structure

```text
multivariate-anomaly-detection/
├── .github/workflows/ci.yml        # Automated CPU lint, tests, and smoke test
├── configs/
│   ├── params.json                 # Default CLI configuration
│   └── synthetic_benchmark.json    # Synthetic verification benchmark config
├── docs/
│   ├── audit.md                    # Technical summary of methodology fixes
│   ├── data-card.md                # Data context, schemas, and checksums
│   ├── experimental-protocol.md    # Evaluation design and metric definitions
│   ├── legacy-experiment.md        # Original course notebook record
│   ├── reproducibility.md          # Environment and figure traceability
│   ├── results.md                  # Detailed verification tables & notes
│   └── figures/                    # SVG and 300 DPI PNG figures
├── notebooks/                      # Historical course notebooks (provenance)
├── results/synthetic_benchmark/    # Saved manifests, scores, and metrics
├── scripts/
│   ├── generate_synthetic.py       # Deterministic fixture generator
│   ├── run_benchmark.py            # Multi-seed benchmark runner
│   ├── generate_figures.py         # Figure generation from saved outputs
│   └── smoke_test.py               # Fast CPU end-to-end smoke test
├── src/
│   ├── baselines.py                # Z-score L2, PCA, Isolation Forest
│   ├── data_loader.py              # Validation, splitting, scaling, windowing
│   ├── evaluate.py                 # Batched inference & safe checkpoint load
│   ├── experiment.py               # Multi-seed runner & manifest writer
│   ├── metrics.py                  # Threshold calibration & metric suite
│   ├── model.py                    # LSTMAutoencoder definition
│   ├── plotting.py                 # Matplotlib publication figures
│   ├── preprocessing.py            # Compatibility wrapper for notebooks
│   ├── synthetic.py                # Synthetic labeled time-series generator
│   ├── train.py                    # Training loop with validation tracking
│   └── utils.py                    # Seeding, hashing, environment metadata
├── tests/test_pipeline.py          # Unit and integration test suite
├── CITATION.cff                    # Software citation metadata
├── LICENSE                         # MIT License
├── main.py                         # Root CLI entry point
├── requirements.txt                # Core dependency wrapper
├── requirements-core.txt           # Core CPU dependencies
└── requirements-optional.txt       # Optional notebook dependencies
```

## Technologies

- **Deep learning:** PyTorch (CPU-compatible)
- **Scientific computing:** NumPy, Pandas, scikit-learn
- **Visualization:** Matplotlib (SVG / 300 DPI PNG)
- **Configuration & testing:** PyYAML, pytest, ruff, GitHub Actions

## Author and Citation

- **Author:** Lophiso Feleke
- **Affiliation:** University of Genoa
- **GitHub:** [https://github.com/Lophiso](https://github.com/Lophiso)
- **Website:** [https://lophiso.me](https://lophiso.me)
- **ORCID:** [https://orcid.org/0009-0002-3321-0832](https://orcid.org/0009-0002-3321-0832)

Software citation metadata is provided in [CITATION.cff](CITATION.cff). This repository is an academic software project and not a published peer-reviewed paper.

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Malhotra, P., Ramakrishnan, A., Anand, G., Vig, L., Agarwal, P., & Shroff, G. (2016). LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection. *ICML 2016 Anomaly Detection Workshop*.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *IEEE International Conference on Data Mining (ICDM)*.

## License

Source code is licensed under the [MIT License](LICENSE). Any historical third-party or course sensor data previously committed in earlier Git history are not covered by the MIT license.
