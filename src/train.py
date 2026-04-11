"""Training logic for the LSTM autoencoder anomaly detection model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import prepare_windows_from_csv
from src.model import LSTMAutoencoder
from src.utils import ensure_parent_dir, save_json, select_device, set_seed


def train(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> dict[str, list[float]]:
    """Train an autoencoder on windowed sensor data.

    Args:
        model: Autoencoder model instance.
        train_loader: DataLoader containing training windows.
        device: Torch device used for training.
        epochs: Number of training epochs.
        learning_rate: Adam optimizer learning rate.

    Returns:
        Dictionary with tracked loss history.
    """

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history: dict[str, list[float]] = {"train_loss": []}

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        average_loss = epoch_loss / len(train_loader)
        history["train_loss"].append(average_loss)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.6f}")

    return history


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    """Run end-to-end training from config.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        Summary of training outputs and metrics.
    """

    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    train_cfg = config["training"]
    artifacts_cfg = config["artifacts"]

    set_seed(train_cfg["seed"])
    device = select_device()

    windows, _ = prepare_windows_from_csv(
        csv_path=data_cfg["raw_csv"],
        normalization=prep_cfg["normalization"],
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        label_column=data_cfg["label_column"],
        normal_only=train_cfg["train_on_normal_only"],
        normal_label=train_cfg["normal_label"],
    )
    if windows.shape[0] == 0:
        raise ValueError("No training windows created. Check window_size and step_size.")

    x_tensor = torch.tensor(windows, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(x_tensor),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
    )

    model = LSTMAutoencoder(
        seq_len=x_tensor.shape[1],
        n_features=x_tensor.shape[2],
        embedding_dim=train_cfg["embedding_dim"],
    ).to(device)

    history = train(
        model=model,
        train_loader=train_loader,
        device=device,
        epochs=train_cfg["epochs"],
        learning_rate=train_cfg["learning_rate"],
    )

    model_path = artifacts_cfg["model_path"]
    history_path = artifacts_cfg["history_path"]
    ensure_parent_dir(model_path)
    torch.save(model.state_dict(), model_path)
    save_json(history, history_path)

    return {
        "model_path": model_path,
        "history_path": history_path,
        "num_windows": int(x_tensor.shape[0]),
        "device": str(device),
        "final_train_loss": history["train_loss"][-1],
    }
