# Reproducibility Guide

## Hardware & Runtime Requirements

- Tested on Linux `x86_64` CPU (Python `3.12.3`, PyTorch `2.16.0+cpu`, NumPy `2.5.5`, Pandas `3.1.2`, scikit-learn `1.10.0`, Matplotlib `3.11.2`).
- Total wall-clock time for both 5-seed benchmarks combined: **~11 s** on CPU (< 2 GB RAM).
- No GPU and no external API keys are required for core reproduction.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-core.txt pytest ruff
```

Optional notebook and LLM prototype dependencies live in `requirements-optional.txt`.

## Verification Commands

```bash
ruff check src scripts tests main.py --ignore E501
pytest -q
python scripts/smoke_test.py
```

## Exact Benchmark Regeneration

```bash
python scripts/generate_synthetic.py --output data/raw/synthetic_telemetry.csv
python scripts/run_benchmark.py --config configs/synthetic_benchmark.json --output-dir results/synthetic_benchmark

git show 6aefcac:data/filtered_sensor_data.csv > data/raw/filtered_sensor_data.csv
python scripts/run_benchmark.py --config configs/recovered_telemetry.json --output-dir results/recovered_telemetry

python scripts/generate_figures.py
```

## Figure Traceability Matrix

| Figure | Source Files | Command |
| :--- | :--- | :--- |
| `docs/figures/fig1_recovered_telemetry_traces.{png,svg}` | `data/raw/filtered_sensor_data.csv`, `results/recovered_telemetry/split_manifest.json` | `python scripts/generate_figures.py` |
| `docs/figures/fig2_protocol_and_architecture.{png,svg}` | Programmatic from `src/model.py` & protocol constants (`W=50, S=25, d=64`) | `python scripts/generate_figures.py` |
| `docs/figures/fig3_training_validation_curves.{png,svg}` | `results/*/lstm_train_histories.json` | `python scripts/generate_figures.py` |
| `docs/figures/fig4_anomaly_score_timelines.{png,svg}` | `results/*/window_scores.csv` | `python scripts/generate_figures.py` |
| `docs/figures/fig5_synthetic_roc_pr.{png,svg}` | `results/synthetic_benchmark/window_scores.csv` | `python scripts/generate_figures.py` |
| `docs/figures/fig6_synthetic_diagnostics.{png,svg}` | `results/synthetic_benchmark/metrics_summary.json`, `results/synthetic_benchmark/window_scores.csv` | `python scripts/generate_figures.py` |
