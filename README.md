# Multivariate Time-Series Anomaly Detection with LSTM Autoencoders

A reproducible, CPU-compatible research portfolio artifact refactoring an earlier course project into a leak-free evaluation pipeline for multivariate time-series anomaly detection.

> **Important status note:** This repository is a **research engineering artifact**, not a peer-reviewed paper. The original labeled dataset (`filtered_sensor_data_with_labels.csv`) referenced in legacy notebooks is **missing** from the repository and git history. The unlabeled sensor file (`filtered_sensor_data.csv`, 4,894 rows) was recovered from git commit `6aefcac` with **unverified provenance and license**. All supervised metrics below come exclusively from a **deterministic synthetic benchmark** used to verify pipeline correctness—never misrepresented as real telemetry performance.

## What Is and Is Not Demonstrated

- **Demonstrated:**
  - Leak-free chronological split-before-windowing with disjointness assertions and saved split manifests.
  - Train-only feature normalization persisted alongside feature order; no refitting on validation or test.
  - Validation-only threshold calibration (`score >= threshold` aligned with `roc_curve`) locked before test.
  - Fair comparison of the original `LSTMAutoencoder` against trivial baselines (`always_normal`, `always_anomalous`), `ZScoreL2Baseline`, `PCAReconstructionBaseline`, and `IsolationForestBaseline` across 5 seeds (`42–46`).
  - Pre-registered metrics: AUROC, average precision (**AP**), precision, recall, F1, specificity, balanced accuracy, confusion matrix, prevalence, false positives, and episode-level event detection / delay.
  - Transparent diagnostic findings on the recovered unlabeled telemetry (strong monotonic non-stationarity causes train-only `MinMaxScaler` extrapolation and near-100% flagging on the test slice).
- **Not demonstrated:**
  - Reproduction of legacy supervised metrics (`CM [[7,8],[42,137]]`, `ROC-AUC 0.561`) because the labeled CSV is missing.
  - Real-world autonomous-system detection accuracy, cross-vehicle generalization, or real-time deployment latency.

## Repository Map

```text
autoencoder-anomaly-detection/
├── .github/workflows/ci.yml       # CPU smoke-test & unit-test CI
├── configs/
│   ├── params.json                # Default CLI config
│   ├── recovered_telemetry.json   # Unlabeled recovered CSV (5 seeds)
│   └── synthetic_benchmark.json   # Deterministic synthetic benchmark (5 seeds)
├── docs/
│   ├── audit.md                   # Critical leakage & methodology audit
│   ├── data-card.md               # Dataset inventory, checksums, provenance
│   ├── experimental-protocol.md   # Pre-registered protocol & metrics
│   ├── legacy-experiment.md       # Unverified historical notebook outputs
│   ├── reproducibility.md         # Exact commands & environment guide
│   ├── results.md                 # Full tables, findings & release audit
│   └── figures/                   # Traceable SVG + 300 dpi PNG figures
├── notebooks/                     # Legacy notebooks preserved for provenance
├── results/                       # Lightweight run manifests, scores & metrics
│   ├── recovered_telemetry/
│   └── synthetic_benchmark/
├── scripts/
│   ├── generate_synthetic.py      # Deterministic labeled fixture generator
│   ├── run_benchmark.py           # Leak-free multi-seed experiment runner
│   ├── generate_figures.py        # Matplotlib figures from saved outputs
│   └── smoke_test.py              # One-command CPU synthetic smoke test
├── src/
│   ├── baselines.py               # Z-score L2, PCA recon, Isolation Forest
│   ├── data_loader.py             # Validation, split, scaler, contiguous windows
│   ├── evaluate.py                # Batched inference & safe checkpoint load
│   ├── experiment.py              # End-to-end runner & provenance manifest
│   ├── metrics.py                 # Threshold calibration & metric suite
│   ├── model.py                   # Primary LSTMAutoencoder (PyTorch)
│   ├── plotting.py                # Publication-quality figure generation
│   ├── preprocessing.py           # Legacy compatibility wrapper
│   ├── synthetic.py               # Synthetic labeled telemetry generator
│   ├── train.py                   # Train + val loss tracking
│   ├── utils.py                   # Seeding, hashing, env info, IO
│   └── src_llm_anomaly_explainer_Version1.py  # Isolated experimental prototype
├── tests/test_pipeline.py         # Unit & integration tests (10 tests)
├── main.py                        # Root CLI entry point
├── requirements-core.txt          # Core CPU pipeline dependencies
├── requirements-optional.txt      # Optional notebooks & LLM prototype
└── LICENSE                        # MIT License (code only)
```

## Quickstart (CPU)

```bash
git clone https://github.com/Lophiso/autoencoder-anomaly-detection.git
cd autoencoder-anomaly-detection
git checkout research-artifact-v2

python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-core.txt pytest ruff

# 1. Run unit tests & synthetic smoke test (no external data or API keys required)
pytest -q
python scripts/smoke_test.py

# 2. Reproduce synthetic labeled benchmark & figures
python scripts/generate_synthetic.py --output data/raw/synthetic_telemetry.csv
python scripts/run_benchmark.py --config configs/synthetic_benchmark.json --output-dir results/synthetic_benchmark

# 3. Optionally recover unlabeled legacy CSV from git history and run unsupervised benchmark
git show 6aefcac:data/filtered_sensor_data.csv > data/raw/filtered_sensor_data.csv
python scripts/run_benchmark.py --config configs/recovered_telemetry.json --output-dir results/recovered_telemetry
python scripts/generate_figures.py
```

## Protocol & Architecture

![Protocol and LSTM Autoencoder Architecture](docs/figures/fig2_protocol_and_architecture.png)

## Key Results

### A. Synthetic Labeled Benchmark (Pipeline Verification Only — 5 Seeds)

*Source: `results/synthetic_benchmark/metrics_summary.csv`. Test window prevalence: `13/23 = 0.5652`. Variability is **SD across seeds 42–46**, not a generalization interval.*

| Model | AUROC | AP | F1 | Balanced Acc. | FP | Event Det. Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Always Normal | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.0 | 0.000 |
| Always Anomalous | 0.500 ± 0.000 | 0.565 ± 0.000 | 0.722 ± 0.000 | 0.500 ± 0.000 | 10.0 | 1.000 |
| Z-score L2 | 0.992 ± 0.000 | 0.995 ± 0.000 | 0.960 ± 0.000 | 0.962 ± 0.000 | 0.0 | 1.000 |
| PCA Reconstruction | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.0 | 1.000 |
| Isolation Forest | 0.928 ± 0.037 | 0.954 ± 0.021 | 0.847 ± 0.040 | 0.855 ± 0.039 | 0.6 | 1.000 |
| **LSTM Autoencoder** | **0.988 ± 0.004** | **0.992 ± 0.003** | **0.960 ± 0.000** | **0.962 ± 0.000** | **0.0** | **1.000** |

![Synthetic Benchmark Diagnostics](docs/figures/fig6_synthetic_diagnostics.png)

### B. Recovered Unlabeled Telemetry (`filtered_sensor_data.csv`, 4,894 rows)

Without ground-truth labels, only unsupervised score behavior is reported. Removing full-dataset normalization leakage exposes strong monotonic drift across the 27.3 s recording (position, GPS, and velocity increase continuously), causing reconstruction models calibrated on the validation slice to flag **99.5% (`lstm_ae`)** and **100% (`pca_recon`)** of test windows.

![Anomaly Score Timelines](docs/figures/fig4_anomaly_score_timelines.png)

Full tables, ROC/PR curves, training curves, and the legacy notebook audit are documented in [docs/results.md](docs/results.md) and [docs/legacy-experiment.md](docs/legacy-experiment.md).

## Documentation

- [docs/legacy-experiment.md](docs/legacy-experiment.md) — Recovered historical evidence & reconciliation with old README placeholders
- [docs/audit.md](docs/audit.md) — Leakage, temporal integrity, and code audit
- [docs/experimental-protocol.md](docs/experimental-protocol.md) — Pre-registered splits, baselines, and metrics
- [docs/data-card.md](docs/data-card.md) — Checksums, schemas, and unknown-license status
- [docs/results.md](docs/results.md) — Full results, negative findings, and release audit
- [docs/reproducibility.md](docs/reproducibility.md) — Environment, commands, and figure traceability

## Limitations

1. **Missing labeled dataset:** `filtered_sensor_data_with_labels.csv` is absent; supervised real-telemetry performance is unverified.
2. **Single recording:** The recovered unlabeled file is a single ~27.3 s sequence with irregular sampling (`1.45–48.05 ms`); overlapping windows are autocorrelated and not independent units for significance testing.
3. **Unverified data license:** Raw telemetry is excluded from `HEAD` and must not be redistributed without owner verification.
4. **Isolated experimental prototype:** `src/src_llm_anomaly_explainer_Version1.py` is unverified, uses simulated errors, and is excluded from core reproduction.

## License

Code is released under the [MIT License](LICENSE) (Copyright 2026 Lophiso). The license and provenance of the recovered historical telemetry file are **unknown** and are not covered by the code MIT license.
