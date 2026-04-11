# Autoencoder Anomaly Detection for Autonomous Systems

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Project Overview

This repository implements an end-to-end anomaly detection pipeline for autonomous system sensor streams using an LSTM autoencoder. The model learns to reconstruct normal temporal behavior and flags deviations using reconstruction error.

The codebase is intentionally structured to be modular, reproducible, and easy to audit in both academic and industry settings.

## Dataset

The project expects multivariate time-series sensor data in CSV format under data/raw.

Optional supervised evaluation is supported when a binary label column is present.

- Expected label column name: label
- Typical workflow: train on normal windows, evaluate via percentile or ROC-derived threshold

## Repository Structure

```text
autoencoder-anomaly-detection/
├── artifacts/
│   ├── metrics/
│   │   └── .gitkeep
│   └── models/
│       └── .gitkeep
├── configs/
│   └── params.json
├── data/
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Training_Exploration.ipynb
│   └── 03_Evaluation_Exploration.ipynb
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   ├── utils.py
│   └── preprocessing.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/Lophiso/autoencoder-anomaly-detection.git
cd autoencoder-anomaly-detection

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# Place your dataset at data/raw/filtered_sensor_data.csv
# Optional labeled dataset: data/raw/filtered_sensor_data_with_labels.csv

# Run both training and evaluation
python main.py --config configs/params.json

# Run only training
python main.py --config configs/params.json --train

# Run only evaluation
python main.py --config configs/params.json --evaluate
```

## Configuration

All paths and hyperparameters are centralized in configs/params.json:

- Data paths and label column
- Windowing and normalization settings
- Training hyperparameters
- Evaluation threshold strategy
- Artifact output paths

## Results

Add your final experiment outputs in this section.

- Placeholder: training loss curve image
- Placeholder: ROC curve and ROC-AUC
- Placeholder: precision, recall, F1, and confusion matrix

Example placeholder:

```text
![Loss Curve](docs/results/loss_curve.png)
ROC-AUC: 0.91
F1: 0.84
```

## License

MIT License
