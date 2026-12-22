"""Training logic for the LSTM autoencoder anomaly detection model."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import (
    build_partition_windows,
    chronological_split,
    fit_scaler,
    load_dataframe,
    split_features_and_labels,
    transform_features,
)
from src.model import LSTMAutoencoder
from src.utils import ensure_parent_dir, save_json, select_device, set_seed


def evaluate_loader_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Compute average reconstruction loss over a DataLoader without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            batch_len = batch_x.shape[0]
            total_loss += float(loss.item()) * batch_len
            total_items += batch_len
    return total_loss / max(total_items, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    val_loader: DataLoader | None = None,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Train an autoencoder on windowed data and optionally track validation loss."""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_len = batch_x.shape[0]
            total_loss += float(loss.item()) * batch_len
            total_items += batch_len

        train_loss = total_loss / max(total_items, 1)
        history["train_loss"].append(train_loss)

        if val_loader is not None:
            val_loss = evaluate_loader_loss(model, val_loader, criterion, device)
            history["val_loss"].append(val_loss)
            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.6f} - val_loss: {val_loss:.6f}"
                )
        elif verbose:
            print(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.6f}")

    return history


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    """Run leak-free chronological training from config (legacy CLI compatibility)."""
    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    train_cfg = config["training"]
    artifacts_cfg = config["artifacts"]
    split_cfg = config.get("split", {"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2})

    set_seed(train_cfg["seed"])
    device = select_device(prefer_cpu=True)

    df = load_dataframe(data_cfg["raw_csv"])
    part = chronological_split(
        df,
        train_frac=split_cfg["train_frac"],
        val_frac=split_cfg["val_frac"],
        test_frac=split_cfg["test_frac"],
        label_column=data_cfg.get("label_column", "label"),
        timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
        window_size=prep_cfg["window_size"],
    )

    train_feat_df, train_labels = split_features_and_labels(
        part.train_df, label_column=data_cfg.get("label_column", "label")
    )
    val_feat_df, val_labels = split_features_and_labels(
        part.val_df, label_column=data_cfg.get("label_column", "label")
    )
    train_raw = train_feat_df[part.feature_columns].to_numpy(dtype=float)
    val_raw = val_feat_df[part.feature_columns].to_numpy(dtype=float)

    if train_cfg["train_on_normal_only"] and train_labels is not None:
        fit_mask = train_labels == train_cfg["normal_label"]
        if not fit_mask.any():
            raise ValueError("No normal observations available in train partition to fit scaler.")
        scaler, scaler_params = fit_scaler(train_raw[fit_mask], method=prep_cfg["normalization"])
    else:
        scaler, scaler_params = fit_scaler(train_raw, method=prep_cfg["normalization"])

    train_scaled = transform_features(train_raw, scaler)
    val_scaled = transform_features(val_raw, scaler)

    train_ws = build_partition_windows(
        train_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=part.train_df.index.to_numpy(),
        labels=train_labels,
        normal_only=train_cfg["train_on_normal_only"],
        normal_label=train_cfg["normal_label"],
    )
    val_ws = build_partition_windows(
        val_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=part.val_df.index.to_numpy(),
        labels=val_labels,
        normal_only=False,
    )
    if train_ws.windows.shape[0] == 0:
        raise ValueError("No training windows created. Check window_size and step_size.")

    x_train = torch.tensor(train_ws.windows, dtype=torch.float32)
    x_val = torch.tensor(val_ws.windows, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(x_train), batch_size=train_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val), batch_size=train_cfg["batch_size"], shuffle=False)

    model = LSTMAutoencoder(
        seq_len=x_train.shape[1],
        n_features=x_train.shape[2],
        embedding_dim=train_cfg["embedding_dim"],
    ).to(device)

    t0 = time.perf_counter()
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=train_cfg["epochs"],
        learning_rate=train_cfg["learning_rate"],
    )
    elapsed_s = time.perf_counter() - t0

    model_path = artifacts_cfg["model_path"]
    history_path = artifacts_cfg["history_path"]
    ensure_parent_dir(model_path)
    torch.save(model.state_dict(), model_path)
    save_json(history, history_path)

    # Persist scaler + feature metadata next to model for leak-free evaluation
    meta_path = str(model_path) + ".meta.json"
    save_json(
        {
            "feature_columns": part.feature_columns,
            "scaler": scaler_params,
            "split_manifest": part.manifest,
            "window_size": prep_cfg["window_size"],
            "step_size": prep_cfg["step_size"],
            "embedding_dim": train_cfg["embedding_dim"],
            "train_seconds": elapsed_s,
        },
        meta_path,
    )

    return {
        "model_path": model_path,
        "history_path": history_path,
        "metadata_path": meta_path,
        "num_train_windows": int(x_train.shape[0]),
        "num_val_windows": int(x_val.shape[0]),
        "device": str(device),
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
        "train_seconds": elapsed_s,
    }
