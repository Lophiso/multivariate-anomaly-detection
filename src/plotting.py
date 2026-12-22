"""Publication-quality, traceable Matplotlib figure generation from saved run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "lstm_ae": "#0072B2",
    "pca_recon": "#E69F00",
    "isolation_forest": "#009E73",
    "zscore_l2": "#CC79A7",
    "always_anomalous": "#7F7F7F",
    "always_normal": "#B0B0B0",
    "train": "#D5E8D4",
    "val": "#FFF2CC",
    "test": "#DAE8FC",
    "anomaly": "#D55E00",
    "threshold": "#D55E00",
}

DISPLAY_NAMES = {
    "lstm_ae": "LSTM Autoencoder",
    "pca_recon": "PCA Reconstruction",
    "isolation_forest": "Isolation Forest",
    "zscore_l2": "Z-score L2",
    "always_anomalous": "Always Anomalous",
    "always_normal": "Always Normal",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for ext in ("png", "svg"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None)
        saved.append(str(path))
    plt.close(fig)
    return saved


def plot_recovered_telemetry_traces(
    csv_path: str | Path,
    split_manifest_path: str | Path,
    out_dir: str | Path,
) -> list[str]:
    """Plot representative feature traces and sampling interval of recovered unlabeled CSV."""
    _apply_style()
    df = pd.read_csv(csv_path)
    split = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    t = df["timestamp"].to_numpy(dtype=np.float64) - float(df["timestamp"].iloc[0])

    tr_end = split["ranges"]["train"][1]
    va_end = split["ranges"]["val"][1]
    t_tr_end = float(t[tr_end - 1])
    t_va_end = float(t[va_end - 1])

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 7.6), sharex=True)
    groups = [
        ("IMU Angular Velocity (unit unverified)", ["imu_angular_velocity.x", "imu_angular_velocity.y", "imu_angular_velocity.z"]),
        ("IMU Linear Acceleration (unit unverified)", ["imu_linear_acceleration.x", "imu_linear_acceleration.y", "imu_linear_acceleration.z"]),
        ("Velocity Vector (unit unverified)", ["vel_vector.x", "vel_vector.y", "vel_vector.z"]),
        ("Sampling Interval Δt (ms)", None),
    ]
    colors = ["#0072B2", "#E69F00", "#009E73"]

    for i, (ax, (title, cols)) in enumerate(zip(axes, groups)):
        ax.axvspan(0, t_tr_end, color=PALETTE["train"], alpha=0.45, zorder=0)
        ax.axvspan(t_tr_end, t_va_end, color=PALETTE["val"], alpha=0.45, zorder=0)
        ax.axvspan(t_va_end, float(t[-1]), color=PALETTE["test"], alpha=0.45, zorder=0)
        ax.axvline(t_tr_end, color="#555555", linestyle="--", linewidth=0.9)
        ax.axvline(t_va_end, color="#555555", linestyle="--", linewidth=0.9)
        if cols is not None:
            for col, color in zip(cols, colors):
                ax.plot(t, df[col].to_numpy(), linewidth=0.9, label=col.split(".")[-1], color=color)
            ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", framealpha=0.85)
        else:
            dt_ms = np.diff(t) * 1000.0
            ax.plot(t[1:], dt_ms, linewidth=0.7, color="#333333", label="Δt (ms)")
            ax.set_ylabel("ms")
        ax.set_title(title, loc="left", fontsize=9.8, pad=18 if i == 0 else 6)

    # Partition labels above top subplot to avoid colliding with legend
    axes[0].text(t_tr_end * 0.5, 1.03, "Train (60%)", ha="center", va="bottom", fontsize=9, fontweight="bold", transform=axes[0].get_xaxis_transform())
    axes[0].text((t_tr_end + t_va_end) * 0.5, 1.03, "Val (20%)", ha="center", va="bottom", fontsize=9, fontweight="bold", transform=axes[0].get_xaxis_transform())
    axes[0].text((t_va_end + float(t[-1])) * 0.5, 1.03, "Test (20%)", ha="center", va="bottom", fontsize=9, fontweight="bold", transform=axes[0].get_xaxis_transform())

    axes[-1].set_xlabel("Elapsed time from first sample (s)")
    fig.suptitle(
        "Recovered Unlabeled Telemetry Traces & Chronological Partitioning (n = 4,894 rows)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig1_recovered_telemetry_traces")


def plot_protocol_and_architecture(
    out_dir: str | Path,
    window_size: int = 50,
    step_size: int = 25,
    embedding_dim: int = 64,
    n_features_real: int = 15,
) -> list[str]:
    """Programmatic schematic of leak-free split/windowing protocol and LSTM AE dimensions."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.4), gridspec_kw={"height_ratios": [1.0, 1.05]})

    for ax in (ax1, ax2):
        ax.axis("off")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 10)

    # Panel A: Split-before-windowing protocol
    ax1.set_title("A. Leak-Free Chronological Split-Before-Windowing Protocol", loc="left", fontsize=11, pad=6)
    blocks = [
        (2, 54, "Train (60%)\nFit scaler ONLY here\nBuild contiguous windows", PALETTE["train"]),
        (58, 18, "Val (20%)\nTransform only\nCalibrate threshold", PALETTE["val"]),
        (78, 18, "Test (20%)\nTransform only\nLocked evaluation", PALETTE["test"]),
    ]
    for x, w, txt, fc in blocks:
        rect = mpatches.FancyBboxPatch((x, 4.3), w, 3.8, boxstyle="round,pad=0.25", facecolor=fc, edgecolor="#333333", linewidth=1.1)
        ax1.add_patch(rect)
        ax1.text(x + w / 2, 6.2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold")

    ax1.annotate("Disjoint row boundaries\n(no shared observations)", xy=(57, 4.2), xytext=(57, 1.5),
                 ha="center", fontsize=8, color="#333333",
                 arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.0})
    ax1.annotate("", xy=(77, 4.2), xytext=(57, 2.3),
                 arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.0})
    ax1.text(29, 2.1, f"Sliding window W={window_size}, stride S={step_size} (any-anomaly window label if labeled)", ha="center", fontsize=8.4, color="#333333")

    # Panel B: LSTM Autoencoder architecture
    ax2.set_title("B. LSTM Autoencoder Tensor Flow (src/model.py)", loc="left", fontsize=11, pad=6)
    stages = [
        (2, 16, f"Input Window\n[B, {window_size}, F]\n(F={n_features_real} real / 6 synth)", "#EAEAEA"),
        (22, 17, f"Encoder LSTM\n1 layer, hidden={embedding_dim}\nbatch_first=True", "#CBE4F9"),
        (43, 14, f"Latent h_T\n[1, B, {embedding_dim}]\nRepeat ×{window_size}", "#FDE2B8"),
        (61, 17, f"Decoder LSTM\n1 layer, hidden=F\ninput_size={embedding_dim}", "#CBE4F9"),
        (82, 16, f"Reconstruction\n[B, {window_size}, F]\nScore = MSE", "#D5E8D4"),
    ]
    for i, (x, w, txt, fc) in enumerate(stages):
        rect = mpatches.FancyBboxPatch((x, 2.8), w, 4.6, boxstyle="round,pad=0.25", facecolor=fc, edgecolor="#333333", linewidth=1.1)
        ax2.add_patch(rect)
        ax2.text(x + w / 2, 5.1, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
        if i < len(stages) - 1:
            next_x = stages[i + 1][0]
            ax2.annotate("", xy=(next_x - 0.3, 5.1), xytext=(x + w + 0.3, 5.1),
                         arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.2})

    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig2_protocol_and_architecture")


def plot_training_curves(
    real_histories_path: str | Path,
    synth_histories_path: str | Path,
    out_dir: str | Path,
) -> list[str]:
    """Plot real train/val MSE curves (mean ± SD across seeds) for both datasets."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    specs = [
        (axes[0], real_histories_path, "Recovered Unlabeled Telemetry (5 seeds)"),
        (axes[1], synth_histories_path, "Synthetic Labeled Benchmark (5 seeds)"),
    ]
    for ax, path, title in specs:
        hist = json.loads(Path(path).read_text(encoding="utf-8"))
        train_mat = np.asarray([v["train_loss"] for v in hist.values()], dtype=np.float64)
        val_mat = np.asarray([v["val_loss"] for v in hist.values()], dtype=np.float64)
        epochs = np.arange(1, train_mat.shape[1] + 1)

        tr_mean, tr_std = train_mat.mean(axis=0), train_mat.std(axis=0, ddof=1)
        va_mean, va_std = val_mat.mean(axis=0), val_mat.std(axis=0, ddof=1)

        ax.plot(epochs, tr_mean, color=PALETTE["lstm_ae"], linewidth=2.0, label="Train MSE (mean)")
        ax.fill_between(epochs, tr_mean - tr_std, tr_mean + tr_std, color=PALETTE["lstm_ae"], alpha=0.18, label="Train ±1 SD")
        ax.plot(epochs, va_mean, color=PALETTE["anomaly"], linestyle="--", linewidth=2.0, label="Val MSE (mean)")
        ax.fill_between(epochs, va_mean - va_std, va_mean + va_std, color=PALETTE["anomaly"], alpha=0.15, label="Val ±1 SD")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("LSTM Autoencoder Training and Validation Loss (Seed Variability)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig3_training_validation_curves")


def plot_score_timelines(
    real_scores_csv: str | Path,
    synth_scores_csv: str | Path,
    out_dir: str | Path,
    seed: int = 42,
) -> list[str]:
    """Plot LSTM AE anomaly scores over chronological window indices for val and test."""
    _apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4))

    for ax, csv_path, title, has_labels in [
        (axes[0], real_scores_csv, "A. Recovered Unlabeled Telemetry — LSTM AE Score (seed 42, val-calibrated 95th pct threshold)", False),
        (axes[1], synth_scores_csv, "B. Synthetic Labeled Benchmark — LSTM AE Score (seed 42, val-calibrated threshold vs true episodes)", True),
    ]:
        df = pd.read_csv(csv_path)
        sub = df[(df["model"] == "lstm_ae") & (df["seed"] == seed)].copy()
        sub = sub.sort_values(["start_row"]).reset_index(drop=True)
        x = np.arange(len(sub))
        val_mask = sub["partition"] == "val"
        n_val = int(val_mask.sum())
        th = float(sub["threshold"].iloc[0])

        ax.axvspan(0, n_val - 0.5, color=PALETTE["val"], alpha=0.35, label="Validation partition")
        ax.axvspan(n_val - 0.5, len(sub) - 0.5, color=PALETTE["test"], alpha=0.30, label="Test partition")
        if has_labels and "label" in sub.columns:
            anom_idx = np.where(sub["label"].to_numpy() == 1)[0]
            for idx in anom_idx:
                ax.axvspan(idx - 0.5, idx + 0.5, color=PALETTE["anomaly"], alpha=0.18, zorder=1)
            ax.plot([], [], color=PALETTE["anomaly"], alpha=0.45, linewidth=6, label="True anomaly window")

        ax.plot(x, sub["score"].to_numpy(), color=PALETTE["lstm_ae"], linewidth=1.6, marker="o", markersize=3.2, label="MSE score")
        ax.axhline(th, color=PALETTE["threshold"], linestyle="--", linewidth=1.4, label=f"Val threshold = {th:.4f}")
        flagged = np.where(sub["prediction"].to_numpy() == 1)[0]
        if len(flagged) > 0:
            ax.scatter(flagged, sub["score"].to_numpy()[flagged], color=PALETTE["anomaly"], marker="x", s=38, zorder=5, label="Flagged (score ≥ th)")
        ax.axvline(n_val - 0.5, color="#333333", linestyle=":", linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Reconstruction MSE")
        ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.88, fontsize=8)

    axes[1].set_xlabel("Chronological window index (Validation followed by Test)")
    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig4_anomaly_score_timelines")


def plot_synthetic_roc_pr(
    synth_scores_csv: str | Path,
    out_dir: str | Path,
    seed: int = 42,
) -> list[str]:
    """Plot ROC and Precision–Recall curves on the synthetic benchmark test set."""
    _apply_style()
    df = pd.read_csv(synth_scores_csv)
    test_df = df[df["partition"] == "test"].copy()

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    models = ["lstm_ae", "pca_recon", "isolation_forest", "zscore_l2"]
    linestyles = ["-", "--", "-.", ":"]
    prevalence = None

    for m, ls in zip(models, linestyles):
        sub = test_df[test_df["model"] == m]
        if m in {"lstm_ae", "isolation_forest"}:
            sub = sub[sub["seed"] == seed]
        y_true = sub["label"].to_numpy(dtype=int)
        scores = sub["score"].to_numpy(dtype=np.float64)
        prevalence = float(y_true.mean())

        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)

        ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=2.0, color=PALETTE[m], label=f"{DISPLAY_NAMES[m]} (AUROC={auc:.3f})")
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=2.0, color=PALETTE[m], label=f"{DISPLAY_NAMES[m]} (AP={ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle=":", color="#666666", linewidth=1.2, label="Chance (0.500)")
    ax_roc.set_title("A. ROC Curve (Synthetic Test Set)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    if prevalence is not None:
        ax_pr.axhline(prevalence, linestyle=":", color="#666666", linewidth=1.2, label=f"Prevalence baseline ({prevalence:.3f})")
    ax_pr.set_title("B. Precision–Recall Curve (Synthetic Test Set)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Synthetic Benchmark Discrimination Curves (seed 42; NOT real telemetry)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig5_synthetic_roc_pr")


def plot_synthetic_diagnostics(
    synth_metrics_json: str | Path,
    synth_scores_csv: str | Path,
    out_dir: str | Path,
    seed: int = 42,
) -> list[str]:
    """Plot confusion matrix (count + normalized), score distribution, and baseline bar chart."""
    _apply_style()
    metrics = json.loads(Path(synth_metrics_json).read_text(encoding="utf-8"))
    df = pd.read_csv(synth_scores_csv)
    lstm_test = df[(df["model"] == "lstm_ae") & (df["seed"] == seed) & (df["partition"] == "test")]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # Panel A: Confusion matrix (seed 42)
    lstm_run = next(r for r in metrics["lstm_ae"]["runs"] if r["seed"] == seed)
    cm = np.asarray(lstm_run["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks([0, 1], ["Pred Normal", "Pred Anomaly"])
    axes[0].set_yticks([0, 1], ["True Normal", "True Anomaly"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            axes[0].text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=color, fontweight="bold", fontsize=9.5)
    axes[0].set_title(f"A. Confusion Matrix (LSTM AE, seed {seed})")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: Score distribution histogram
    norm_scores = lstm_test[lstm_test["label"] == 0]["score"].to_numpy()
    anom_scores = lstm_test[lstm_test["label"] == 1]["score"].to_numpy()
    th = float(lstm_test["threshold"].iloc[0])
    bins = np.linspace(0, max(float(lstm_test["score"].max()), th * 1.1), 16)
    axes[1].hist(norm_scores, bins=bins, alpha=0.65, color=PALETTE["lstm_ae"], label=f"Normal (n={len(norm_scores)})", edgecolor="white")
    axes[1].hist(anom_scores, bins=bins, alpha=0.65, color=PALETTE["anomaly"], label=f"Anomaly (n={len(anom_scores)})", edgecolor="white")
    axes[1].axvline(th, color="#222222", linestyle="--", linewidth=1.6, label=f"Val th={th:.4f}")
    axes[1].set_title("B. Test Score Distribution (LSTM AE)")
    axes[1].set_xlabel("Reconstruction MSE")
    axes[1].set_ylabel("Window Count")
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8)

    # Panel C: Model comparison (F1 & Balanced Accuracy, mean ± SD across seeds)
    order = ["lstm_ae", "pca_recon", "isolation_forest", "zscore_l2", "always_anomalous"]
    x = np.arange(len(order))
    width = 0.36
    f1_means = [metrics[m]["aggregate"]["f1"]["mean"] for m in order]
    f1_stds = [metrics[m]["aggregate"]["f1"]["std"] for m in order]
    ba_means = [metrics[m]["aggregate"]["balanced_accuracy"]["mean"] for m in order]
    ba_stds = [metrics[m]["aggregate"]["balanced_accuracy"]["std"] for m in order]

    axes[2].bar(x - width / 2, f1_means, width, yerr=f1_stds, capsize=3, color=PALETTE["lstm_ae"], label="F1")
    axes[2].bar(x + width / 2, ba_means, width, yerr=ba_stds, capsize=3, color=PALETTE["isolation_forest"], label="Balanced Acc.")
    axes[2].set_xticks(x, ["LSTM\nAE", "PCA\nRecon", "Iso.\nForest", "Z-score\nL2", "Always\nAnom."], fontsize=8.5)
    axes[2].set_ylim(0, 1.24)
    axes[2].set_ylabel("Score")
    axes[2].set_title("C. Test Comparison (mean ± SD, 5 seeds)")
    axes[2].legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=8)

    fig.suptitle("Synthetic Benchmark Diagnostics (NOT real telemetry performance)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, Path(out_dir), "fig6_synthetic_diagnostics")
