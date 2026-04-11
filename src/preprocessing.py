"""Legacy preprocessing wrapper maintained for notebook compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data_loader import build_windows, load_dataframe, normalize_features

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "filtered_sensor_data.csv"


def load_data(path: Optional[str] = None) -> pd.DataFrame:
    """Load data using the legacy API.

    Args:
        path: Optional CSV path.

    Returns:
        Loaded dataframe.
    """

    return load_dataframe(path or DEFAULT_DATA_PATH)


def normalize_data(df: pd.DataFrame, method: str = "minmax") -> np.ndarray:
    """Normalize features using the legacy API.

    Args:
        df: Input dataframe.
        method: minmax or zscore.

    Returns:
        Normalized features.
    """

    normalized, _ = normalize_features(df, method=method)
    return normalized


def segment_windows(data: np.ndarray, window_size: int = 50, step_size: int = 25) -> np.ndarray:
    """Build windows using the legacy API.

    Args:
        data: Input array.
        window_size: Window length.
        step_size: Shift between windows.

    Returns:
        Windowed array.
    """

    return build_windows(data, window_size=window_size, step_size=step_size)
