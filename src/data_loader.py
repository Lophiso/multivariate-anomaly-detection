"""Leak-free data loading, validation, splitting, scaling, and windowing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils import hash_dict


@dataclass(frozen=True)
class PartitionedData:
    """Chronological or group-disjoint raw partitions prior to windowing."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_columns: list[str]
    label_column: str | None
    timestamp_column: str | None
    group_column: str | None
    manifest: dict[str, Any]


@dataclass(frozen=True)
class WindowSet:
    """Windowed tensor alongside its source row spans and optional labels."""

    windows: np.ndarray  # [num_windows, window_size, n_features]
    start_indices: np.ndarray  # original dataframe row index for window start
    end_indices: np.ndarray  # exclusive original dataframe row index for window end
    labels: np.ndarray | None  # [num_windows] binary any-anomaly label
    row_labels: np.ndarray | None  # [num_windows, window_size] raw row labels
    timestamps: np.ndarray | None  # [num_windows] window end timestamp


def load_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load a sensor dataset from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at: {path}")
    return pd.read_csv(path)


def validate_dataframe(
    df: pd.DataFrame,
    expected_features: list[str] | None = None,
    label_column: str | None = "label",
    timestamp_column: str | None = "timestamp",
    group_column: str | None = None,
) -> dict[str, Any]:
    """Validate schema, missingness, non-finite values, duplicates, and timestamps.

    Raises:
        ValueError: If critical schema or data-integrity violations are found.
    """
    if df.empty:
        raise ValueError("Input dataframe is empty.")

    ts_col = timestamp_column if timestamp_column and timestamp_column in df.columns else None
    lbl_col = label_column if label_column and label_column in df.columns else None
    grp_col = group_column if group_column and group_column in df.columns else None

    excluded = {c for c in (ts_col, lbl_col, grp_col) if c is not None}
    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns found after excluding metadata columns.")

    if expected_features is not None:
        missing = [c for c in expected_features if c not in df.columns]
        extra = [c for c in feature_cols if c not in expected_features]
        if missing or extra:
            raise ValueError(
                f"Schema mismatch: missing={missing}, unexpected={extra}."
            )
        feature_cols = list(expected_features)

    # Check numeric types, NaNs, and infinities
    feat_df = df[feature_cols]
    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(feat_df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns detected: {non_numeric}")

    values = feat_df.to_numpy(dtype=np.float64)
    missing_count = int(np.isnan(values).sum())
    nonfinite_count = int((~np.isfinite(values)).sum())
    if missing_count > 0 or nonfinite_count > 0:
        raise ValueError(
            f"Feature matrix contains missing={missing_count}, nonfinite={nonfinite_count} values."
        )

    dup_rows = int(df.duplicated().sum())
    report: dict[str, Any] = {
        "num_rows": len(df),
        "num_columns": int(df.shape[1]),
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "timestamp_column": ts_col,
        "label_column": lbl_col,
        "group_column": grp_col,
        "missing_values": missing_count,
        "nonfinite_values": nonfinite_count,
        "duplicate_rows": dup_rows,
    }

    if ts_col is not None:
        if grp_col is not None:
            non_mono = 0
            dup_ts = 0
            for _, g in df.groupby(grp_col, sort=False):
                diffs = np.diff(g[ts_col].to_numpy(dtype=np.float64))
                non_mono += int((diffs < 0).sum())
                dup_ts += int((diffs == 0).sum())
        else:
            ts_vals = df[ts_col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(ts_vals)):
                raise ValueError("Timestamp column contains non-finite values.")
            diffs = np.diff(ts_vals)
            non_mono = int((diffs < 0).sum())
            dup_ts = int((diffs == 0).sum())
            if len(diffs) > 0:
                report["timestamp_min"] = float(ts_vals[0])
                report["timestamp_max"] = float(ts_vals[-1])
                report["duration_s"] = float(ts_vals[-1] - ts_vals[0])
                report["dt_min_s"] = float(np.min(diffs))
                report["dt_mean_s"] = float(np.mean(diffs))
                report["dt_max_s"] = float(np.max(diffs))
        if non_mono > 0:
            raise ValueError(f"Timestamps are not monotonically non-decreasing ({non_mono} violations).")
        report["duplicate_timestamps"] = dup_ts

    if lbl_col is not None:
        uniq = sorted(df[lbl_col].dropna().unique().tolist())
        if df[lbl_col].isna().any():
            raise ValueError("Label column contains missing values.")
        if not set(uniq).issubset({0, 1}):
            raise ValueError(f"Expected binary labels {{0, 1}}, found: {uniq}")
        report["label_counts"] = {str(int(k)): int((df[lbl_col] == k).sum()) for k in uniq}
        report["row_prevalence"] = float(df[lbl_col].mean())
    else:
        report["label_counts"] = None
        report["row_prevalence"] = None

    return report


def split_features_and_labels(
    df: pd.DataFrame,
    label_column: str = "label",
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Split features and labels if a label column is available."""
    labels: np.ndarray | None = None
    features = df.copy()
    if label_column in features.columns:
        labels = features[label_column].to_numpy(dtype=int)
        features = features.drop(columns=[label_column])
    return features, labels


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    label_column: str | None = "label",
    timestamp_column: str | None = "timestamp",
    window_size: int = 50,
) -> PartitionedData:
    """Split a single ordered time series chronologically BEFORE windowing.

    Asserts strict disjointness of underlying observation indices and minimum length.
    """
    total = train_frac + val_frac + test_frac
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {total}.")

    validation = validate_dataframe(
        df, label_column=label_column, timestamp_column=timestamp_column
    )
    n = len(df)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    n_test = n - n_train - n_val

    if min(n_train, n_val, n_test) < window_size:
        raise ValueError(
            f"Insufficient data for window_size={window_size}: "
            f"train={n_train}, val={n_val}, test={n_test}."
        )

    # Keep original positional indices to verify disjointness
    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train : n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val :].copy()

    train_idx = set(range(n_train))
    val_idx = set(range(n_train, n_train + n_val))
    test_idx = set(range(n_train + n_val, n))
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert len(train_idx) + len(val_idx) + len(test_idx) == n

    manifest_core = {
        "strategy": "chronological",
        "num_rows": n,
        "ranges": {
            "train": [0, n_train],
            "val": [n_train, n_train + n_val],
            "test": [n_train + n_val, n],
        },
        "fractions": {"train": train_frac, "val": val_frac, "test": test_frac},
        "feature_columns": validation["feature_columns"],
        "label_column": validation["label_column"],
        "timestamp_column": validation["timestamp_column"],
    }
    manifest = {**manifest_core, "split_hash": hash_dict(manifest_core)}

    return PartitionedData(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_columns=validation["feature_columns"],
        label_column=validation["label_column"],
        timestamp_column=validation["timestamp_column"],
        group_column=None,
        manifest=manifest,
    )


def fit_scaler(
    train_features: np.ndarray,
    method: str = "minmax",
) -> tuple[MinMaxScaler | StandardScaler, dict[str, Any]]:
    """Fit normalization scaler ONLY on eligible training observations."""
    if method == "minmax":
        scaler: MinMaxScaler | StandardScaler = MinMaxScaler()
    elif method == "zscore":
        scaler = StandardScaler()
    else:
        raise ValueError("method must be one of: minmax, zscore")

    scaler.fit(train_features)
    if method == "minmax":
        params = {
            "method": method,
            "data_min": scaler.data_min_.tolist(),
            "data_max": scaler.data_max_.tolist(),
            "scale": scaler.scale_.tolist(),
            "min_offset": scaler.min_.tolist(),
        }
    else:
        params = {
            "method": method,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }
    return scaler, params


def transform_features(
    features: np.ndarray,
    scaler: MinMaxScaler | StandardScaler,
) -> np.ndarray:
    """Apply an already-fitted scaler without refitting."""
    return scaler.transform(features)


def normalize_features(
    features: pd.DataFrame,
    method: str = "minmax",
    scaler: MinMaxScaler | StandardScaler | None = None,
) -> tuple[np.ndarray, MinMaxScaler | StandardScaler]:
    """Compatibility helper; prefers passing a pre-fitted scaler for val/test."""
    clean_features = features.copy()
    ts_cols = [c for c in clean_features.columns if c.lower() == "timestamp"]
    if ts_cols:
        clean_features = clean_features.drop(columns=ts_cols)
    arr = clean_features.to_numpy(dtype=np.float64)
    if scaler is None:
        scaler, _ = fit_scaler(arr, method=method)
    return transform_features(arr, scaler), scaler


def build_windows(data: np.ndarray, window_size: int = 50, step_size: int = 25) -> np.ndarray:
    """Create sliding windows from a contiguous feature matrix."""
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive integers.")
    if len(data) < window_size:
        return np.empty((0, window_size, data.shape[1]), dtype=data.dtype)
    windows = [
        data[start : start + window_size]
        for start in range(0, len(data) - window_size + 1, step_size)
    ]
    return np.asarray(windows)


def build_window_labels(
    labels: np.ndarray,
    window_size: int = 50,
    step_size: int = 25,
) -> np.ndarray:
    """Convert row-level labels to window-level labels using any-anomaly semantics."""
    if len(labels) < window_size:
        return np.empty((0,), dtype=int)
    return np.asarray(
        [
            int(np.max(labels[start : start + window_size]))
            for start in range(0, len(labels) - window_size + 1, step_size)
        ],
        dtype=int,
    )


def build_partition_windows(
    scaled_features: np.ndarray,
    window_size: int,
    step_size: int,
    original_indices: np.ndarray,
    labels: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    normal_only: bool = False,
    normal_label: int = 0,
) -> WindowSet:
    """Build windows within contiguous spans only.

    When ``normal_only=True`` and labels are provided, windows are constructed strictly
    inside contiguous normal runs—disconnected normal segments are NEVER concatenated.
    """
    n = len(scaled_features)
    n_features = scaled_features.shape[1]

    if normal_only and labels is not None:
        is_normal = (labels == normal_label).astype(bool)
        spans: list[tuple[int, int]] = []
        start_pos: int | None = None
        for i, flag in enumerate(is_normal):
            if flag and start_pos is None:
                start_pos = i
            elif not flag and start_pos is not None:
                spans.append((start_pos, i))
                start_pos = None
        if start_pos is not None:
            spans.append((start_pos, n))
    else:
        spans = [(0, n)]

    win_list: list[np.ndarray] = []
    start_idx_list: list[int] = []
    end_idx_list: list[int] = []
    win_lbl_list: list[int] = []
    row_lbl_list: list[np.ndarray] = []
    ts_list: list[float] = []

    for s, e in spans:
        if e - s < window_size:
            continue
        for pos in range(s, e - window_size + 1, step_size):
            win_list.append(scaled_features[pos : pos + window_size])
            start_idx_list.append(int(original_indices[pos]))
            end_idx_list.append(int(original_indices[pos + window_size - 1]) + 1)
            if labels is not None:
                rl = labels[pos : pos + window_size]
                row_lbl_list.append(rl)
                win_lbl_list.append(int(np.max(rl)))
            if timestamps is not None:
                ts_list.append(float(timestamps[pos + window_size - 1]))

    if not win_list:
        return WindowSet(
            windows=np.empty((0, window_size, n_features), dtype=np.float32),
            start_indices=np.empty((0,), dtype=int),
            end_indices=np.empty((0,), dtype=int),
            labels=np.empty((0,), dtype=int) if labels is not None else None,
            row_labels=np.empty((0, window_size), dtype=int) if labels is not None else None,
            timestamps=np.empty((0,), dtype=np.float64) if timestamps is not None else None,
        )

    return WindowSet(
        windows=np.asarray(win_list, dtype=np.float32),
        start_indices=np.asarray(start_idx_list, dtype=int),
        end_indices=np.asarray(end_idx_list, dtype=int),
        labels=np.asarray(win_lbl_list, dtype=int) if labels is not None else None,
        row_labels=np.asarray(row_lbl_list, dtype=int) if labels is not None else None,
        timestamps=np.asarray(ts_list, dtype=np.float64) if timestamps is not None else None,
    )
