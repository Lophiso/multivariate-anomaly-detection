#!/usr/bin/env python3
"""Generate publication-quality SVG and 300 DPI PNG figures from synthetic verification outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plotting import (
    plot_confusion_and_baselines,
    plot_pipeline_and_architecture,
    plot_roc_pr_curves,
    plot_score_timeline_and_threshold,
    plot_training_validation_loss,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from saved synthetic run outputs.")
    parser.add_argument("--synth-dir", type=str, default="results/synthetic_benchmark")
    parser.add_argument("--out-dir", type=str, default="docs/figures")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    synth_dir = Path(args.synth_dir)
    out_dir = Path(args.out_dir)

    saved: list[str] = []
    saved.extend(plot_pipeline_and_architecture(out_dir=out_dir))
    saved.extend(
        plot_training_validation_loss(
            synth_histories_path=synth_dir / "lstm_train_histories.json",
            out_dir=out_dir,
        )
    )
    saved.extend(
        plot_score_timeline_and_threshold(
            synth_scores_csv=synth_dir / "window_scores.csv",
            out_dir=out_dir,
            seed=args.seed,
        )
    )
    saved.extend(
        plot_roc_pr_curves(
            synth_scores_csv=synth_dir / "window_scores.csv",
            out_dir=out_dir,
            seed=args.seed,
        )
    )
    saved.extend(
        plot_confusion_and_baselines(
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
