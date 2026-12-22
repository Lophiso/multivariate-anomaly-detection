#!/usr/bin/env python3
"""Generate the deterministic synthetic labeled telemetry fixture for smoke testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic import generate_synthetic_telemetry
from src.utils import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic labeled telemetry CSV.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/synthetic_telemetry.csv",
        help="Destination CSV path.",
    )
    parser.add_argument("--num-rows", type=int, default=3000)
    parser.add_argument("--n-features", type=int, default=6)
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()

    out = Path(args.output)
    df = generate_synthetic_telemetry(
        num_rows=args.num_rows,
        n_features=args.n_features,
        seed=args.seed,
        output_path=out,
    )
    print(f"Generated synthetic fixture: {out}")
    print(f"  rows={len(df)}, cols={df.shape[1]}, label_prevalence={df['label'].mean():.4f}")
    print(f"  sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
