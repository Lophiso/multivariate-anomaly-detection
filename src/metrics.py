"""Validation-only threshold calibration and pre-registered anomaly metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def choose_validation_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray | None = None,
    strategy: str = "val_percentile",
    percentile: float = 95.0,
    normal_label: int = 0,
) -> tuple[float, dict[str, Any]]:
    """Calibrate decision threshold exclusively on the validation partition.

    The decision rule is aligned with ``roc_curve``: predict anomaly if
    ``score >= threshold``.
    """
    if len(val_scores) == 0:
        raise ValueError("Validation scores are empty; cannot calibrate threshold.")

    if strategy in {"val_youden", "roc"} and val_labels is not None and len(np.unique(val_labels)) > 1:
        fpr, tpr, thresholds = roc_curve(val_labels, val_scores)
        j = tpr - fpr
        best_idx = int(np.argmax(j))
        threshold = float(thresholds[best_idx])
        meta = {
            "strategy": "val_youden",
            "calibration_partition": "val",
            "youden_j": float(j[best_idx]),
            "val_tpr": float(tpr[best_idx]),
            "val_fpr": float(fpr[best_idx]),
            "decision_rule": "score >= threshold",
        }
        return threshold, meta

    if strategy in {"val_percentile", "percentile"} or val_labels is None:
        if val_labels is not None:
            normal_mask = val_labels == normal_label
            if np.any(normal_mask):
                ref_scores = val_scores[normal_mask]
                source = "val_normal"
            else:
                ref_scores = val_scores
                source = "val_all_no_normal_present"
        else:
            ref_scores = val_scores
            source = "val_unlabeled"
        threshold = float(np.percentile(ref_scores, percentile))
        meta = {
            "strategy": "val_percentile",
            "calibration_partition": source,
            "percentile": float(percentile),
            "n_calibration_windows": len(ref_scores),
            "decision_rule": "score >= threshold",
        }
        return threshold, meta

    raise ValueError(
        f"Unsupported threshold strategy '{strategy}' for available validation labels."
    )


def extract_episodes(row_labels: np.ndarray, start_offset: int = 0) -> list[tuple[int, int]]:
    """Extract contiguous positive anomaly episodes as ``(start, end_exclusive)`` row indices."""
    episodes: list[tuple[int, int]] = []
    start: int | None = None
    for i, val in enumerate(row_labels):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            episodes.append((start_offset + start, start_offset + i))
            start = None
    if start is not None:
        episodes.append((start_offset + start, start_offset + len(row_labels)))
    return episodes


def compute_event_metrics(
    predictions: np.ndarray,
    window_starts: np.ndarray,
    window_ends: np.ndarray,
    episodes: list[tuple[int, int]],
) -> dict[str, Any]:
    """Compute episode-level detection rate and detection delay.

    An episode is considered detected if at least one window overlapping the episode
    is predicted positive. Delay is measured from episode start to the start (and end)
    of the first overlapping positive window (in samples).
    """
    if not episodes:
        return {
            "num_episodes": 0,
            "episodes_detected": 0,
            "event_detection_rate": None,
            "mean_detection_delay_samples": None,
            "per_episode": [],
        }

    detected = 0
    delays: list[int] = []
    per_ep: list[dict[str, Any]] = []
    for ep_start, ep_end in episodes:
        overlapping = np.where((window_ends > ep_start) & (window_starts < ep_end))[0]
        hit_indices = overlapping[predictions[overlapping] == 1]
        if len(hit_indices) > 0:
            first_hit = int(hit_indices[0])
            # Detection time is the window end minus 1 (when the window completes)
            delay_samples = max(0, int(window_ends[first_hit] - 1 - ep_start))
            detected += 1
            delays.append(delay_samples)
            per_ep.append(
                {
                    "episode_start": ep_start,
                    "episode_end": ep_end,
                    "detected": True,
                    "first_window_index": first_hit,
                    "delay_samples": delay_samples,
                }
            )
        else:
            per_ep.append(
                {
                    "episode_start": ep_start,
                    "episode_end": ep_end,
                    "detected": False,
                    "first_window_index": None,
                    "delay_samples": None,
                }
            )

    return {
        "num_episodes": len(episodes),
        "episodes_detected": detected,
        "event_detection_rate": float(detected / len(episodes)),
        "mean_detection_delay_samples": float(np.mean(delays)) if delays else None,
        "per_episode": per_ep,
    }


def compute_classification_metrics(
    scores: np.ndarray,
    threshold: float,
    labels: np.ndarray | None = None,
    predictions_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pre-registered anomaly detection metrics with safe single-class handling."""
    if predictions_override is not None:
        predictions = np.asarray(predictions_override, dtype=int)
    else:
        predictions = (scores >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "threshold": float(threshold) if np.isfinite(threshold) else None,
        "num_windows": len(scores),
        "num_anomalies_predicted": int(predictions.sum()),
        "predicted_positive_rate": float(predictions.mean()) if len(predictions) else 0.0,
        "score_mean": float(np.mean(scores)) if len(scores) else None,
        "score_std": float(np.std(scores)) if len(scores) else None,
        "score_min": float(np.min(scores)) if len(scores) else None,
        "score_max": float(np.max(scores)) if len(scores) else None,
        "score_p95": float(np.percentile(scores, 95)) if len(scores) else None,
    }

    if labels is None or len(labels) != len(predictions):
        return metrics

    labels_arr = np.asarray(labels, dtype=int)
    prevalence = float(labels_arr.mean()) if len(labels_arr) else 0.0
    cm = confusion_matrix(labels_arr, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    has_both_classes = len(np.unique(labels_arr)) > 1

    metrics.update(
        {
            "prevalence": prevalence,
            "confusion_matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "false_positives": fp,
            "precision": float(precision_score(labels_arr, predictions, zero_division=0)),
            "recall": float(recall_score(labels_arr, predictions, zero_division=0)),
            "f1": float(f1_score(labels_arr, predictions, zero_division=0)),
            "specificity": specificity,
            "balanced_accuracy": (
                float(balanced_accuracy_score(labels_arr, predictions)) if has_both_classes else None
            ),
            "auroc": float(roc_auc_score(labels_arr, scores)) if has_both_classes else None,
            "ap": float(average_precision_score(labels_arr, scores)) if has_both_classes else None,
        }
    )
    return metrics
