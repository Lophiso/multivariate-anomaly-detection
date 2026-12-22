"""Comparable classical and statistical baselines for windowed anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


class ZScoreL2Baseline:
    """Mean squared standardized deviation computed with train-only mean and std."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, train_windows: np.ndarray) -> ZScoreL2Baseline:
        # train_windows: [N, W, F]
        flat = train_windows.reshape(-1, train_windows.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_ = np.maximum(flat.std(axis=0), self.eps)
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Baseline must be fitted before scoring.")
        z = (windows - self.mean_) / self.std_
        return np.mean(z**2, axis=(1, 2)).astype(np.float64)


class PCAReconstructionBaseline:
    """Window-level PCA reconstruction MSE baseline."""

    def __init__(self, n_components: float = 0.95) -> None:
        self.n_components = n_components
        self.pca_: PCA | None = None

    def fit(self, train_windows: np.ndarray) -> PCAReconstructionBaseline:
        n, w, f = train_windows.shape
        flat = train_windows.reshape(n, w * f)
        max_comp = min(flat.shape[0], flat.shape[1])
        n_comp = self.n_components
        if isinstance(n_comp, int) and n_comp > max_comp:
            n_comp = max_comp
        self.pca_ = PCA(n_components=n_comp)
        self.pca_.fit(flat)
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        if self.pca_ is None:
            raise RuntimeError("Baseline must be fitted before scoring.")
        n, w, f = windows.shape
        flat = windows.reshape(n, w * f)
        recon = self.pca_.inverse_transform(self.pca_.transform(flat))
        return np.mean((flat - recon) ** 2, axis=1).astype(np.float64)


class IsolationForestBaseline:
    """Isolation Forest operating on flattened window representations."""

    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model_: IsolationForest | None = None

    def fit(self, train_windows: np.ndarray) -> IsolationForestBaseline:
        n, w, f = train_windows.shape
        flat = train_windows.reshape(n, w * f)
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            contamination="auto",
        )
        self.model_.fit(flat)
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Baseline must be fitted before scoring.")
        n, w, f = windows.shape
        flat = windows.reshape(n, w * f)
        # Negate decision_function so higher score means more anomalous.
        return (-self.model_.decision_function(flat)).astype(np.float64)
