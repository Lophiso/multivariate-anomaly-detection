"""Shared utility helpers for configuration, reproducibility, and IO."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a JSON or YAML configuration file.

    Args:
        config_path: Path to a .json, .yml, or .yaml config file.

    Returns:
        Parsed config dictionary.

    Raises:
        ValueError: If the file extension is unsupported.
    """

    path = Path(config_path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("config file must end with .yaml, .yml, or .json")


def set_seed(seed: int) -> None:
    """Set deterministic seeds where possible.

    Args:
        seed: Seed value for pseudo-random number generators.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_parent_dir(path: str | Path) -> None:
    """Create parent directories for an output file path.

    Args:
        path: File path whose parent directories should exist.
    """

    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict[str, Any], output_path: str | Path) -> None:
    """Persist a dictionary as pretty JSON.

    Args:
        payload: Serializable dictionary.
        output_path: Destination JSON path.
    """

    ensure_parent_dir(output_path)
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_device() -> torch.device:
    """Select compute device.

    Returns:
        CUDA device when available, otherwise CPU.
    """

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
