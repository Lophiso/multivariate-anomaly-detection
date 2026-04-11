"""Root command-line entry point for training and evaluation."""

from __future__ import annotations

import argparse

from src.evaluate import run_evaluation
from src.train import run_training
from src.utils import load_config


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed argparse namespace.
    """

    parser = argparse.ArgumentParser(description="Autoencoder anomaly detection pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/params.json",
        help="Path to YAML or JSON configuration file.",
    )
    parser.add_argument("--train", action="store_true", help="Run model training.")
    parser.add_argument("--evaluate", action="store_true", help="Run model evaluation.")
    return parser.parse_args()


def main() -> None:
    """Execute the selected pipeline stages."""

    args = parse_args()
    config = load_config(args.config)

    run_train = args.train
    run_eval = args.evaluate
    if not run_train and not run_eval:
        run_train = True
        run_eval = True

    if run_train:
        train_summary = run_training(config)
        print("Training summary:")
        for key, value in train_summary.items():
            print(f"  {key}: {value}")

    if run_eval:
        eval_summary = run_evaluation(config)
        print("Evaluation summary:")
        for key, value in eval_summary.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
