"""Data loading and preprocessing utilities for time-series anomaly detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load a sensor dataset from CSV.

    Args:
        csv_path: Absolute or relative path to the CSV file.

    Returns:
        Dataframe containing the dataset.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at: {path}")
    return pd.read_csv(path)


def split_features_and_labels(
    df: pd.DataFrame,
    label_column: str = "label",
) -> tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Split features and labels if a label column is available.

    Args:
        df: Input dataframe.
        label_column: Name of the anomaly label column.

    Returns:
        Tuple of feature dataframe and optional label array.
    """

    labels: Optional[np.ndarray] = None
    features = df.copy()
    if label_column in features.columns:
        labels = features[label_column].to_numpy()
        features = features.drop(columns=[label_column])
    return features, labels


def normalize_features(
    features: pd.DataFrame,
    method: str = "minmax",
) -> tuple[np.ndarray, MinMaxScaler | StandardScaler]:
    """Normalize feature values.

    Args:
        features: Input feature dataframe.
        method: Normalization method, either minmax or zscore.

    Returns:
        Tuple of normalized numpy array and fitted scaler.

    Raises:
        ValueError: If the normalization method is unsupported.
    """

    clean_features = features.copy()
    timestamp_columns = [c for c in clean_features.columns if c.lower() == "timestamp"]
    if timestamp_columns:
        clean_features = clean_features.drop(columns=timestamp_columns)

    if method == "minmax":
        scaler: MinMaxScaler | StandardScaler = MinMaxScaler()
    elif method == "zscore":
        scaler = StandardScaler()
    else:
        raise ValueError("method must be one of: minmax, zscore")

    normalized = scaler.fit_transform(clean_features)
    return normalized, scaler


def build_windows(data: np.ndarray, window_size: int = 50, step_size: int = 25) -> np.ndarray:
    """Create sliding windows from sequential feature data.

    Args:
        data: Feature matrix of shape [num_rows, num_features].
        window_size: Number of timesteps in each window.
        step_size: Shift between consecutive windows.

    Returns:
        Window tensor of shape [num_windows, window_size, num_features].
    """

    windows: list[np.ndarray] = []
    for start in range(0, len(data) - window_size + 1, step_size):
        window = data[start : start + window_size]
        windows.append(window)
    return np.array(windows)


def build_window_labels(
    labels: np.ndarray,
    window_size: int = 50,
    step_size: int = 25,
) -> np.ndarray:
    """Convert row-level labels to window-level labels.

    Args:
        labels: Row-level binary labels where 1 indicates anomaly.
        window_size: Number of timesteps in each window.
        step_size: Shift between consecutive windows.

    Returns:
        Array with one label per window using any-anomaly semantics.
    """

    window_labels: list[int] = []
    for start in range(0, len(labels) - window_size + 1, step_size):
        window = labels[start : start + window_size]
        window_labels.append(int(np.max(window)))
    return np.array(window_labels)


def prepare_windows_from_csv(
    csv_path: str | Path,
    normalization: str,
    window_size: int,
    step_size: int,
    label_column: str = "label",
    normal_only: bool = False,
    normal_label: int = 0,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Prepare model-ready windows from a CSV file.

    Args:
        csv_path: Path to input CSV.
        normalization: minmax or zscore normalization.
        window_size: Number of timesteps in each window.
        step_size: Shift between windows.
        label_column: Label column name if available.
        normal_only: Whether to train only on normal rows.
        normal_label: Label value corresponding to normal samples.

    Returns:
        Tuple of windows and optional window labels.
    """

    df = load_dataframe(csv_path)
    features_df, labels = split_features_and_labels(df, label_column=label_column)

    if normal_only and labels is not None:
        mask = labels == normal_label
        features_df = features_df.loc[mask].reset_index(drop=True)
        labels = labels[mask]

    normalized, _ = normalize_features(features_df, method=normalization)
    windows = build_windows(normalized, window_size=window_size, step_size=step_size)
    window_labels = None
    if labels is not None:
        window_labels = build_window_labels(labels, window_size=window_size, step_size=step_size)
    return windows, window_labels
