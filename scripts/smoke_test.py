#!/usr/bin/env python3
"""CPU end-to-end smoke test using a deterministic synthetic fixture (NOT real telemetry)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import run_experiment
from src.synthetic import generate_synthetic_telemetry


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "synthetic_smoke.csv"
        generate_synthetic_telemetry(num_rows=600, n_features=4, seed=123, output_path=csv_path)

        cfg = {
            "experiment_name": "ci_synthetic_smoke_test",
            "data": {
                "kind": "synthetic_smoke_test",
                "raw_csv": str(csv_path),
                "labeled_csv": str(csv_path),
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
        out_dir = tmp_path / "out"
        res = run_experiment(cfg, output_dir=out_dir)

        expected = [
            "manifest.json",
            "data_validation.json",
            "split_manifest.json",
            "scaler.json",
            "lstm_train_histories.json",
            "window_scores.csv",
            "metrics_summary.json",
            "metrics_summary.csv",
        ]
        missing = [f for f in expected if not (out_dir / f).exists()]
        if missing:
            raise RuntimeError(f"Smoke test missing expected outputs: {missing}")

        lstm_f1 = res["models"]["lstm_ae"]["aggregate"]["f1"]["mean"]
        print(f"Smoke test PASSED (synthetic fixture only). LSTM AE F1={lstm_f1:.4f}")


if __name__ == "__main__":
    main()
