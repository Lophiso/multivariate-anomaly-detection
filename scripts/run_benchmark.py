#!/usr/bin/env python3
"""Run a leak-free multi-seed benchmark experiment and save traceable artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import run_experiment
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free anomaly detection benchmark.")
    parser.add_argument("--config", type=str, required=True, help="JSON/YAML config path.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for run outputs.")
    args = parser.parse_args()

    config = load_config(args.config)
    result = run_experiment(config, output_dir=args.output_dir)
    manifest = result["manifest"]
    print(f"Completed experiment: {manifest['experiment_name']}")
    print(f"  output_dir: {args.output_dir}")
    print(f"  dataset_sha256: {manifest['dataset_sha256']}")
    print(f"  split_hash: {manifest['split_hash']}")
    print(f"  runtime_s: {manifest['total_runtime_seconds']:.2f}")
    print(f"  windows: {manifest['num_windows']}")
    for name, payload in result["models"].items():
        agg = payload["aggregate"]
        f1 = agg["f1"]["mean"] if agg.get("f1") else None
        auroc = agg["auroc"]["mean"] if agg.get("auroc") else None
        p_rate = agg["predicted_positive_rate"]["mean"]
        if f1 is not None:
            print(f"  [{name}] AUROC={auroc if auroc is not None else 'N/A'} F1={f1:.4f} pred_pos={p_rate:.4f}")
        else:
            print(f"  [{name}] unlabeled | score_mean={agg['score_mean']['mean']:.5f} pred_pos={p_rate:.4f}")


if __name__ == "__main__":
    main()
