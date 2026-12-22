"""Unit and integration tests for leak-free anomaly detection pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    build_partition_windows,
    chronological_split,
    fit_scaler,
    transform_features,
    validate_dataframe,
)
from src.experiment import run_experiment
from src.metrics import (
    choose_validation_threshold,
    compute_classification_metrics,
    compute_event_metrics,
    extract_episodes,
)
from src.synthetic import generate_synthetic_telemetry


def test_deterministic_synthetic_fixture():
    df1 = generate_synthetic_telemetry(num_rows=400, n_features=4, seed=99)
    df2 = generate_synthetic_telemetry(num_rows=400, n_features=4, seed=99)
    pd.testing.assert_frame_equal(df1, df2)
    assert "timestamp" in df1.columns
    assert "label" in df1.columns
    assert set(df1["label"].unique()).issubset({0, 1})


def test_split_disjointness_and_chronology():
    df = generate_synthetic_telemetry(num_rows=500, n_features=4, seed=7)
    part = chronological_split(df, train_frac=0.6, val_frac=0.2, test_frac=0.2, window_size=20)
    r = part.manifest["ranges"]
    assert r["train"] == [0, 300]
    assert r["val"] == [300, 400]
    assert r["test"] == [400, 500]
    assert part.train_df["timestamp"].max() < part.val_df["timestamp"].min()
    assert part.val_df["timestamp"].max() < part.test_df["timestamp"].min()


def test_train_only_scaler_isolation():
    train = np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]])
    val_extreme = np.array([[1000.0, -1000.0]])

    scaler, params = fit_scaler(train, method="minmax")
    np.testing.assert_allclose(params["data_min"], [0.0, 10.0])
    np.testing.assert_allclose(params["data_max"], [2.0, 30.0])

    # Transforming extreme validation values must NOT mutate fitted scaler
    transformed = transform_features(val_extreme, scaler)
    assert transformed[0, 0] > 1.0
    np.testing.assert_allclose(scaler.data_max_, [2.0, 30.0])


def test_no_concatenation_of_disconnected_normal_segments():
    # Normal [0..19], anomaly [20..24], normal [25..44]
    feats = np.arange(45, dtype=np.float32).reshape(45, 1)
    labels = np.zeros(45, dtype=int)
    labels[20:25] = 1

    ws = build_partition_windows(
        feats,
        window_size=15,
        step_size=5,
        original_indices=np.arange(45),
        labels=labels,
        normal_only=True,
        normal_label=0,
    )
    assert ws.windows.shape[0] > 0
    for s, e in zip(ws.start_indices, ws.end_indices):
        # Every window must lie strictly inside [0,20) or [25,45), never crossing [20,25)
        assert (e <= 20) or (s >= 25)
        assert np.all(labels[s:e] == 0)


def test_threshold_isolation_from_test():
    val_scores = np.array([0.1, 0.2, 0.3, 0.4, 1.0])
    val_labels = np.array([0, 0, 0, 0, 1])

    th1, meta1 = choose_validation_threshold(val_scores, val_labels, strategy="val_percentile", percentile=75.0)
    th2, meta2 = choose_validation_threshold(val_scores, val_labels, strategy="val_youden")

    assert meta1["calibration_partition"] == "val_normal"
    assert meta2["calibration_partition"] == "val"
    assert np.isclose(th1, np.percentile([0.1, 0.2, 0.3, 0.4], 75.0))
    assert th2 > 0.4

    # Decision rule must be >= threshold
    m = compute_classification_metrics(np.array([th1, th1 - 1e-6]), threshold=th1, labels=np.array([1, 0]))
    assert m["tp"] == 1 and m["tn"] == 1 and m["fp"] == 0 and m["fn"] == 0


def test_schema_mismatch_and_insufficient_data():
    df = pd.DataFrame({"timestamp": [0.0, 1.0, 2.0], "a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="Schema mismatch"):
        validate_dataframe(df, expected_features=["a", "b"])

    with pytest.raises(ValueError, match="Insufficient data"):
        chronological_split(df, window_size=10)


def test_non_monotonic_timestamps_rejected():
    df = pd.DataFrame({"timestamp": [0.0, 2.0, 1.0], "a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="monotonically"):
        validate_dataframe(df)


def test_single_class_metric_behavior():
    scores = np.array([0.1, 0.5, 0.9])
    labels_all_pos = np.array([1, 1, 1])
    m = compute_classification_metrics(scores, threshold=0.4, labels=labels_all_pos)
    assert m["auroc"] is None
    assert m["ap"] is None
    assert m["balanced_accuracy"] is None
    assert m["specificity"] is None
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["prevalence"] == 1.0


def test_event_detection_and_delay():
    row_labels = np.zeros(100, dtype=int)
    row_labels[20:35] = 1
    row_labels[70:80] = 1
    episodes = extract_episodes(row_labels, start_offset=0)
    assert episodes == [(20, 35), (70, 80)]

    starts = np.array([0, 15, 30, 60])
    ends = np.array([20, 35, 50, 80])
    preds = np.array([0, 1, 0, 0])
    ev = compute_event_metrics(preds, starts, ends, episodes)
    assert ev["num_episodes"] == 2
    assert ev["episodes_detected"] == 1
    assert ev["event_detection_rate"] == pytest.approx(0.5)
    assert ev["mean_detection_delay_samples"] == pytest.approx(14.0)


def test_end_to_end_experiment_runner(tmp_path):
    csv_path = tmp_path / "synth.csv"
    generate_synthetic_telemetry(num_rows=600, n_features=4, seed=42, output_path=csv_path)
    cfg = {
        "experiment_name": "pytest_e2e",
        "data": {
            "kind": "synthetic",
            "raw_csv": str(csv_path),
            "label_column": "label",
            "timestamp_column": "timestamp",
        },
        "split": {"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2},
        "preprocessing": {"normalization": "minmax", "window_size": 25, "step_size": 10},
        "training": {
            "seed": 42,
            "seeds": [42],
            "train_on_normal_only": True,
            "normal_label": 0,
            "embedding_dim": 16,
            "batch_size": 16,
            "epochs": 2,
            "learning_rate": 0.005,
        },
        "evaluation": {"threshold_strategy": "val_percentile", "percentile": 95.0},
    }
    out_dir = tmp_path / "run"
    res = run_experiment(cfg, output_dir=out_dir)
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "window_scores.csv").exists()
    assert (out_dir / "metrics_summary.csv").exists()
    assert "lstm_ae" in res["models"]
    assert "pca_recon" in res["models"]
    assert "isolation_forest" in res["models"]
    assert "zscore_l2" in res["models"]
    assert "always_anomalous" in res["models"]
    assert "always_normal" in res["models"]
