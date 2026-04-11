"""Evaluation utilities for anomaly detection using reconstruction error."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from src.data_loader import (
    build_window_labels,
    build_windows,
    load_dataframe,
    normalize_features,
    split_features_and_labels,
)
from src.model import LSTMAutoencoder
from src.utils import save_json, select_device


def compute_reconstruction_errors(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Compute per-window mean squared reconstruction error.

    Args:
        model: Trained autoencoder.
        x_tensor: Input windows with shape [num_windows, seq_len, n_features].
        device: Torch device for inference.

    Returns:
        One anomaly score per window.
    """

    model.eval()
    with torch.no_grad():
        reconstructed = model(x_tensor.to(device))
        mse = torch.mean((x_tensor.to(device) - reconstructed) ** 2, dim=(1, 2))
    return mse.cpu().numpy()


def choose_threshold(
    errors: np.ndarray,
    labels: Optional[np.ndarray],
    strategy: str,
    percentile: float,
) -> float:
    """Select threshold using percentile or ROC optimization.

    Args:
        errors: Reconstruction errors.
        labels: Optional binary labels for each window.
        strategy: threshold strategy, percentile or roc.
        percentile: Percentile for percentile-based thresholding.

    Returns:
        Chosen decision threshold.
    """

    if strategy == "roc" and labels is not None and len(np.unique(labels)) > 1:
        fpr, tpr, thresholds = roc_curve(labels, errors)
        youden_j = tpr - fpr
        return float(thresholds[np.argmax(youden_j)])
    return float(np.percentile(errors, percentile))


def evaluate_predictions(
    errors: np.ndarray,
    threshold: float,
    labels: Optional[np.ndarray],
) -> dict[str, Any]:
    """Generate anomaly metrics from error scores.

    Args:
        errors: Reconstruction errors.
        threshold: Decision threshold.
        labels: Optional ground truth window labels.

    Returns:
        Dictionary of evaluation results.
    """

    predictions = (errors > threshold).astype(int)
    metrics: dict[str, Any] = {
        "threshold": threshold,
        "num_windows": int(len(errors)),
        "num_anomalies_predicted": int(predictions.sum()),
    }

    if labels is not None and len(labels) == len(predictions):
        cm = confusion_matrix(labels, predictions)
        metrics.update(
            {
                "confusion_matrix": cm.tolist(),
                "precision": float(precision_score(labels, predictions, zero_division=0)),
                "recall": float(recall_score(labels, predictions, zero_division=0)),
                "f1": float(f1_score(labels, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(labels, errors)) if len(np.unique(labels)) > 1 else None,
            }
        )

    return metrics


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Run model evaluation from config.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        Dictionary containing evaluation metrics and output path.
    """

    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    artifacts_cfg = config["artifacts"]

    labeled_csv = data_cfg.get("labeled_csv")
    if labeled_csv and Path(labeled_csv).exists():
        eval_csv = labeled_csv
    else:
        eval_csv = data_cfg["raw_csv"]
    df = load_dataframe(eval_csv)
    features, labels = split_features_and_labels(df, label_column=data_cfg["label_column"])

    normalized, _ = normalize_features(features, method=prep_cfg["normalization"])
    windows = build_windows(
        normalized,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
    )
    if windows.shape[0] == 0:
        raise ValueError("No evaluation windows created. Check window_size and step_size.")

    window_labels = None
    if labels is not None:
        window_labels = build_window_labels(
            labels,
            window_size=prep_cfg["window_size"],
            step_size=prep_cfg["step_size"],
        )

    x_tensor = torch.tensor(windows, dtype=torch.float32)
    device = select_device()

    model = LSTMAutoencoder(
        seq_len=x_tensor.shape[1],
        n_features=x_tensor.shape[2],
        embedding_dim=train_cfg["embedding_dim"],
    ).to(device)
    model.load_state_dict(torch.load(artifacts_cfg["model_path"], map_location=device))

    errors = compute_reconstruction_errors(model=model, x_tensor=x_tensor, device=device)
    threshold = choose_threshold(
        errors=errors,
        labels=window_labels,
        strategy=eval_cfg["threshold_strategy"],
        percentile=eval_cfg["percentile"],
    )
    metrics = evaluate_predictions(errors=errors, threshold=threshold, labels=window_labels)

    save_json(metrics, artifacts_cfg["metrics_path"])
    metrics["metrics_path"] = artifacts_cfg["metrics_path"]
    return metrics
