#!/usr/bin/env python3
"""Generate all publication-quality SVG/PNG figures from saved experiment outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plotting import (
    plot_protocol_and_architecture,
    plot_recovered_telemetry_traces,
    plot_score_timelines,
    plot_synthetic_diagnostics,
    plot_synthetic_roc_pr,
    plot_training_curves,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate traceable figures from run outputs.")
    parser.add_argument("--real-csv", type=str, default="data/raw/filtered_sensor_data.csv")
    parser.add_argument("--real-dir", type=str, default="results/recovered_telemetry")
    parser.add_argument("--synth-dir", type=str, default="results/synthetic_benchmark")
    parser.add_argument("--out-dir", type=str, default="docs/figures")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    real_dir = Path(args.real_dir)
    synth_dir = Path(args.synth_dir)
    out_dir = Path(args.out_dir)

    saved: list[str] = []
    if Path(args.real_csv).exists() and (real_dir / "split_manifest.json").exists():
        saved.extend(
            plot_recovered_telemetry_traces(
                csv_path=args.real_csv,
                split_manifest_path=real_dir / "split_manifest.json",
                out_dir=out_dir,
            )
        )
    else:
        print(f"[SKIP] fig1_recovered_telemetry_traces (missing {args.real_csv} or split_manifest.json)")

    saved.extend(plot_protocol_and_architecture(out_dir=out_dir))
    saved.extend(
        plot_training_curves(
            real_histories_path=real_dir / "lstm_train_histories.json",
            synth_histories_path=synth_dir / "lstm_train_histories.json",
            out_dir=out_dir,
        )
    )
    saved.extend(
        plot_score_timelines(
            real_scores_csv=real_dir / "window_scores.csv",
            synth_scores_csv=synth_dir / "window_scores.csv",
            out_dir=out_dir,
            seed=args.seed,
        )
    )
    saved.extend(
        plot_synthetic_roc_pr(
            synth_scores_csv=synth_dir / "window_scores.csv",
            out_dir=out_dir,
            seed=args.seed,
        )
    )
    saved.extend(
        plot_synthetic_diagnostics(
            synth_metrics_json=synth_dir / "metrics_summary.json",
            synth_scores_csv=synth_dir / "window_scores.csv",
            out_dir=out_dir,
            seed=args.seed,
        )
    )

    print(f"Generated {len(saved)} figure files in {out_dir}:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
