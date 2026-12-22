"""Batched, leak-free evaluation utilities for reconstruction-based anomaly detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import (
    build_partition_windows,
    chronological_split,
    load_dataframe,
    split_features_and_labels,
    transform_features,
)
from src.metrics import choose_validation_threshold, compute_classification_metrics
from src.model import LSTMAutoencoder
from src.utils import load_json, save_json, select_device


def compute_reconstruction_errors(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute per-window mean squared reconstruction error in batches."""
    model.eval()
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=False)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            reconstructed = model(batch_x)
            mse = torch.mean((batch_x - reconstructed) ** 2, dim=(1, 2))
            chunks.append(mse.cpu().numpy())
    if not chunks:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(chunks, axis=0).astype(np.float64)


def _restore_scaler(scaler_params: dict[str, Any]) -> MinMaxScaler | StandardScaler:
    """Reconstruct a fitted scikit-learn scaler from saved JSON parameters."""
    method = scaler_params["method"]
    n_features = len(scaler_params["scale"])
    if method == "minmax":
        scaler: MinMaxScaler | StandardScaler = MinMaxScaler()
        scaler.data_min_ = np.asarray(scaler_params["data_min"], dtype=np.float64)
        scaler.data_max_ = np.asarray(scaler_params["data_max"], dtype=np.float64)
        scaler.scale_ = np.asarray(scaler_params["scale"], dtype=np.float64)
        scaler.min_ = np.asarray(scaler_params["min_offset"], dtype=np.float64)
        scaler.n_features_in_ = n_features
        return scaler
    if method == "zscore":
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(scaler_params["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(scaler_params["scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_**2
        scaler.n_features_in_ = n_features
        return scaler
    raise ValueError(f"Unsupported saved scaler method: {method}")


def evaluate_predictions(
    errors: np.ndarray,
    threshold: float,
    labels: np.ndarray | None,
) -> dict[str, Any]:
    """Compatibility wrapper calling the pre-registered metrics suite."""
    return compute_classification_metrics(scores=errors, threshold=threshold, labels=labels)


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a saved checkpoint using saved train-only scaler and val-calibrated threshold."""
    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    artifacts_cfg = config["artifacts"]
    split_cfg = config.get("split", {"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2})

    model_path = Path(artifacts_cfg["model_path"])
    meta_path = Path(str(model_path) + ".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing scaler/split metadata at {meta_path}. Run training first."
        )
    meta = load_json(meta_path)
    scaler = _restore_scaler(meta["scaler"])
    feature_columns = meta["feature_columns"]

    labeled_csv = data_cfg.get("labeled_csv")
    eval_csv = labeled_csv if (labeled_csv and Path(labeled_csv).exists()) else data_cfg["raw_csv"]
    df = load_dataframe(eval_csv)
    part = chronological_split(
        df,
        train_frac=split_cfg["train_frac"],
        val_frac=split_cfg["val_frac"],
        test_frac=split_cfg["test_frac"],
        label_column=data_cfg.get("label_column", "label"),
        timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
        window_size=prep_cfg["window_size"],
    )

    val_feat_df, val_labels = split_features_and_labels(
        part.val_df, label_column=data_cfg.get("label_column", "label")
    )
    test_feat_df, test_labels = split_features_and_labels(
        part.test_df, label_column=data_cfg.get("label_column", "label")
    )
    val_scaled = transform_features(val_feat_df[feature_columns].to_numpy(dtype=float), scaler)
    test_scaled = transform_features(test_feat_df[feature_columns].to_numpy(dtype=float), scaler)

    val_ws = build_partition_windows(
        val_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=part.val_df.index.to_numpy(),
        labels=val_labels,
    )
    test_ws = build_partition_windows(
        test_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=part.test_df.index.to_numpy(),
        labels=test_labels,
    )

    device = select_device(prefer_cpu=True)
    model = LSTMAutoencoder(
        seq_len=prep_cfg["window_size"],
        n_features=len(feature_columns),
        embedding_dim=train_cfg["embedding_dim"],
    ).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    t0 = time.perf_counter()
    val_errors = compute_reconstruction_errors(
        model, torch.tensor(val_ws.windows, dtype=torch.float32), device
    )
    test_errors = compute_reconstruction_errors(
        model, torch.tensor(test_ws.windows, dtype=torch.float32), device
    )
    infer_s = time.perf_counter() - t0

    threshold, th_meta = choose_validation_threshold(
        val_scores=val_errors,
        val_labels=val_ws.labels,
        strategy=eval_cfg.get("threshold_strategy", "val_percentile"),
        percentile=eval_cfg.get("percentile", 95.0),
        normal_label=train_cfg.get("normal_label", 0),
    )

    metrics = compute_classification_metrics(
        scores=test_errors, threshold=threshold, labels=test_ws.labels
    )
    metrics["threshold_calibration"] = th_meta
    metrics["split_hash"] = part.manifest["split_hash"]
    metrics["inference_seconds"] = infer_s
    metrics["offline_windows_per_sec"] = (
        float((len(val_errors) + len(test_errors)) / infer_s) if infer_s > 0 else None
    )

    save_json(metrics, artifacts_cfg["metrics_path"])
    metrics["metrics_path"] = artifacts_cfg["metrics_path"]
    return metrics
