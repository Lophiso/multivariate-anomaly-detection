"""Deterministic synthetic telemetry generator for smoke testing and supervised verification.

IMPORTANT: Data produced by this module are purely synthetic and must NEVER be
represented as real autonomous-system telemetry measurements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_telemetry(
    num_rows: int = 3000,
    n_features: int = 6,
    seed: int = 202604,
    dt_seconds: float = 0.05,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a deterministic, labeled multivariate time series.

    Partition layout (assuming default 60/20/20 chronological split):
    - 0..59%   (train): normal operating dynamics only.
    - 60..79%  (val):   normal dynamics with 2 injected anomaly episodes (spike + drift).
    - 80..99%  (test):  normal dynamics with 3 injected anomaly episodes (spike, drift, variance burst).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_rows, dtype=np.float64) * dt_seconds

    data = np.zeros((num_rows, n_features), dtype=np.float64)
    for j in range(n_features):
        freq = 0.15 + 0.07 * j
        phase = 0.4 * j
        signal = np.sin(2.0 * np.pi * freq * t + phase) + 0.3 * np.cos(
            2.0 * np.pi * (freq * 2.1) * t
        )
        noise = rng.normal(0.0, 0.08, size=num_rows)
        data[:, j] = signal + noise

    labels = np.zeros(num_rows, dtype=int)

    def inject_episode(start_frac: float, length: int, kind: str) -> None:
        s = round(num_rows * start_frac)
        e = min(num_rows, s + length)
        if e <= s:
            return
        labels[s:e] = 1
        if kind == "spike":
            data[s:e, : min(3, n_features)] += 2.8 * rng.choice([-1.0, 1.0], size=(e - s, min(3, n_features)))
        elif kind == "drift":
            ramp = np.linspace(0.0, 3.5, e - s)[:, None]
            data[s:e, : min(2, n_features)] += ramp
        elif kind == "burst":
            data[s:e, :] += rng.normal(0.0, 1.8, size=(e - s, n_features))

    # Validation episodes (60%..80%)
    inject_episode(0.65, 60, "spike")
    inject_episode(0.73, 75, "drift")

    # Test episodes (80%..100%)
    inject_episode(0.84, 55, "spike")
    inject_episode(0.90, 80, "drift")
    inject_episode(0.955, 60, "burst")

    cols = {"timestamp": t}
    for j in range(n_features):
        cols[f"sensor_{j}"] = data[:, j]
    cols["label"] = labels

    df = pd.DataFrame(cols)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
