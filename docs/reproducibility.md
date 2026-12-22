# Reproducibility Guide

## Environment Requirements

- **Tested platform:** Linux `x86_64` CPU
- **Python:** `3.12.3`
- **Core libraries:** PyTorch `2.16.0+cpu`, NumPy `2.5.5`, Pandas `3.1.2`, scikit-learn `1.10.0`, Matplotlib `3.11.2`, PyYAML `6.0.5`
- **Runtime:** ~4 s for the 5-seed synthetic benchmark on CPU; < 2 GB RAM; no GPU or API keys required.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-core.txt pytest ruff
```

Optional notebook dependencies are listed in `requirements-optional.txt`.

## Verification Commands

```bash
ruff check src scripts tests main.py --ignore E501
pytest -q
python scripts/smoke_test.py
```

## Regenerating Outputs and Figures

```bash
python scripts/generate_synthetic.py --output data/raw/synthetic_telemetry.csv
python scripts/run_benchmark.py --config configs/synthetic_benchmark.json --output-dir results/synthetic_benchmark
python scripts/generate_figures.py
```

## Figure Traceability

| Figure | Source Artifacts | Command |
| :--- | :--- | :--- |
| `docs/figures/fig1_pipeline_and_architecture.{png,svg}` | Programmatic from `src/model.py` and config constants (`W=50, S=25, d=64, F=6`) | `python scripts/generate_figures.py` |
| `docs/figures/fig2_training_validation_loss.{png,svg}` | `results/synthetic_benchmark/lstm_train_histories.json` | `python scripts/generate_figures.py` |
| `docs/figures/fig3_score_timeline_and_threshold.{png,svg}` | `results/synthetic_benchmark/window_scores.csv` | `python scripts/generate_figures.py` |
| `docs/figures/fig4_roc_pr_curves.{png,svg}` | `results/synthetic_benchmark/window_scores.csv` | `python scripts/generate_figures.py` |
| `docs/figures/fig5_confusion_and_baselines.{png,svg}` | `results/synthetic_benchmark/metrics_summary.json`, `results/synthetic_benchmark/window_scores.csv` | `python scripts/generate_figures.py` |
