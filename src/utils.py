"""Shared utility helpers for configuration, reproducibility, provenance, and IO."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a JSON or YAML configuration file."""
    path = Path(config_path)
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("config file must end with .yaml, .yml, or .json")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set deterministic seeds where possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_parent_dir(path: str | Path) -> None:
    """Create parent directories for an output file path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict[str, Any] | list[Any], output_path: str | Path) -> None:
    """Persist a JSON-serializable payload with stable formatting."""
    ensure_parent_dir(output_path)
    Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")


def load_json(input_path: str | Path) -> Any:
    """Load a JSON file."""
    return json.loads(Path(input_path).read_text(encoding="utf-8"))


def select_device(prefer_cpu: bool = True) -> torch.device:
    """Select compute device (CPU-compatible default)."""
    if not prefer_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_dict(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable dictionary."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def get_git_commit(cwd: str | Path | None = None) -> str:
    """Return current HEAD git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def get_environment_info() -> dict[str, Any]:
    """Capture runtime library versions and hardware summary (no private paths)."""
    import matplotlib
    import pandas as pd
    import sklearn

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "libraries": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
