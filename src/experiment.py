"""End-to-end leak-free multi-seed experiment runner with full provenance manifests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.baselines import (
    IsolationForestBaseline,
    PCAReconstructionBaseline,
    ZScoreL2Baseline,
)
from src.data_loader import (
    build_partition_windows,
    chronological_split,
    fit_scaler,
    load_dataframe,
    split_features_and_labels,
    transform_features,
    validate_dataframe,
)
from src.evaluate import compute_reconstruction_errors
from src.metrics import (
    choose_validation_threshold,
    compute_classification_metrics,
    compute_event_metrics,
    extract_episodes,
)
from src.model import LSTMAutoencoder
from src.train import train
from src.utils import (
    ensure_parent_dir,
    get_environment_info,
    get_git_commit,
    hash_dict,
    save_json,
    select_device,
    set_seed,
    sha256_file,
)


def _aggregate_seed_metrics(seed_results: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    """Compute mean and SD across seeds for numeric metrics."""
    agg: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in seed_results if r.get(k) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            agg[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "n_seeds": len(arr),
            }
        else:
            agg[k] = None
    return agg


def run_experiment(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Execute a complete leak-free benchmark comparing LSTM AE against baselines.

    Artifacts saved in ``output_dir``:
    - ``manifest.json`` (provenance, checksums, split hash, env, timing)
    - ``data_validation.json``
    - ``split_manifest.json``
    - ``scaler.json``
    - ``lstm_train_history_seed_<s/>.json`` and ``lstm_train_histories.json``
    - ``window_scores.csv`` (per-window scores, predictions, labels, partition)
    - ``metrics_summary.json`` and ``metrics_summary.csv``
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()

    data_cfg = config["data"]
    prep_cfg = config["preprocessing"]
    split_cfg = config.get("split", {"train_frac": 0.6, "val_frac": 0.2, "test_frac": 0.2})
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    seeds: list[int] = list(train_cfg.get("seeds", [train_cfg.get("seed", 42)]))

    csv_path = Path(data_cfg["raw_csv"])
    dataset_sha256 = sha256_file(csv_path)
    df = load_dataframe(csv_path)
    validation = validate_dataframe(
        df,
        label_column=data_cfg.get("label_column", "label"),
        timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
    )
    save_json(validation, out / "data_validation.json")

    part = chronological_split(
        df,
        train_frac=split_cfg["train_frac"],
        val_frac=split_cfg["val_frac"],
        test_frac=split_cfg["test_frac"],
        label_column=data_cfg.get("label_column", "label"),
        timestamp_column=data_cfg.get("timestamp_column", "timestamp"),
        window_size=prep_cfg["window_size"],
    )
    save_json(part.manifest, out / "split_manifest.json")

    lbl_col = data_cfg.get("label_column", "label")
    ts_col = data_cfg.get("timestamp_column", "timestamp")

    tr_feat_df, tr_labels = split_features_and_labels(part.train_df, label_column=lbl_col)
    va_feat_df, va_labels = split_features_and_labels(part.val_df, label_column=lbl_col)
    te_feat_df, te_labels = split_features_and_labels(part.test_df, label_column=lbl_col)

    tr_raw = tr_feat_df[part.feature_columns].to_numpy(dtype=np.float64)
    va_raw = va_feat_df[part.feature_columns].to_numpy(dtype=np.float64)
    te_raw = te_feat_df[part.feature_columns].to_numpy(dtype=np.float64)

    tr_ts = part.train_df[ts_col].to_numpy(dtype=np.float64) if part.timestamp_column else None
    va_ts = part.val_df[ts_col].to_numpy(dtype=np.float64) if part.timestamp_column else None
    te_ts = part.test_df[ts_col].to_numpy(dtype=np.float64) if part.timestamp_column else None

    normal_only = bool(train_cfg.get("train_on_normal_only", True))
    normal_label = int(train_cfg.get("normal_label", 0))

    if normal_only and tr_labels is not None:
        fit_mask = tr_labels == normal_label
        if not np.any(fit_mask):
            raise ValueError("No normal samples in train split.")
        scaler, scaler_params = fit_scaler(tr_raw[fit_mask], method=prep_cfg["normalization"])
    else:
        scaler, scaler_params = fit_scaler(tr_raw, method=prep_cfg["normalization"])

    save_json(
        {"feature_columns": part.feature_columns, "scaler": scaler_params},
        out / "scaler.json",
    )

    tr_scaled = transform_features(tr_raw, scaler)
    va_scaled = transform_features(va_raw, scaler)
    te_scaled = transform_features(te_raw, scaler)

    tr_ws = build_partition_windows(
        tr_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=np.arange(part.manifest["ranges"]["train"][0], part.manifest["ranges"]["train"][1]),
        labels=tr_labels,
        timestamps=tr_ts,
        normal_only=normal_only,
        normal_label=normal_label,
    )
    va_ws = build_partition_windows(
        va_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=np.arange(part.manifest["ranges"]["val"][0], part.manifest["ranges"]["val"][1]),
        labels=va_labels,
        timestamps=va_ts,
        normal_only=False,
    )
    te_ws = build_partition_windows(
        te_scaled,
        window_size=prep_cfg["window_size"],
        step_size=prep_cfg["step_size"],
        original_indices=np.arange(part.manifest["ranges"]["test"][0], part.manifest["ranges"]["test"][1]),
        labels=te_labels,
        timestamps=te_ts,
        normal_only=False,
    )

    test_episodes = (
        extract_episodes(te_labels, start_offset=part.manifest["ranges"]["test"][0])
        if te_labels is not None
        else []
    )

    threshold_strategy = eval_cfg.get("threshold_strategy", "val_percentile")
    percentile = float(eval_cfg.get("percentile", 95.0))
    device = select_device(prefer_cpu=True)

    all_model_results: dict[str, Any] = {}
    score_records: list[dict[str, Any]] = []

    def record_scores(
        model_name: str,
        seed_val: int,
        partition_name: str,
        ws,
        scores: np.ndarray,
        threshold: float,
    ) -> None:
        preds = (scores >= threshold).astype(int) if np.isfinite(threshold) else np.zeros(len(scores), dtype=int)
        for i in range(len(scores)):
            score_records.append(
                {
                    "model": model_name,
                    "seed": seed_val,
                    "partition": partition_name,
                    "window_index": i,
                    "start_row": int(ws.start_indices[i]),
                    "end_row": int(ws.end_indices[i]),
                    "timestamp_end": float(ws.timestamps[i]) if ws.timestamps is not None else None,
                    "score": float(scores[i]),
                    "threshold": float(threshold) if np.isfinite(threshold) else None,
                    "prediction": int(preds[i]),
                    "label": int(ws.labels[i]) if ws.labels is not None else None,
                }
            )

    def eval_single_model(
        name: str,
        seed_val: int,
        val_scores: np.ndarray,
        test_scores: np.ndarray,
        train_s: float,
        infer_s: float,
        preds_override: np.ndarray | None = None,
        fixed_threshold: float | None = None,
    ) -> dict[str, Any]:
        if fixed_threshold is not None:
            th = fixed_threshold
            th_meta = {"strategy": "fixed_trivial", "calibration_partition": "none"}
        else:
            th, th_meta = choose_validation_threshold(
                val_scores=val_scores,
                val_labels=va_ws.labels,
                strategy=threshold_strategy,
                percentile=percentile,
                normal_label=normal_label,
            )
        te_metrics = compute_classification_metrics(
            scores=test_scores,
            threshold=th,
            labels=te_ws.labels,
            predictions_override=preds_override,
        )
        preds_for_events = (
            preds_override
            if preds_override is not None
            else (test_scores >= th).astype(int)
        )
        event_metrics = (
            compute_event_metrics(
                predictions=preds_for_events,
                window_starts=te_ws.start_indices,
                window_ends=te_ws.end_indices,
                episodes=test_episodes,
            )
            if te_labels is not None
            else None
        )
        te_metrics.update(
            {
                "model": name,
                "seed": seed_val,
                "threshold_calibration": th_meta,
                "train_seconds": float(train_s),
                "inference_seconds": float(infer_s),
                "offline_windows_per_sec": (
                    float((len(val_scores) + len(test_scores)) / infer_s) if infer_s > 0 else None
                ),
                "event_metrics": event_metrics,
                "event_detection_rate": event_metrics["event_detection_rate"] if event_metrics else None,
                "mean_detection_delay_samples": (
                    event_metrics["mean_detection_delay_samples"] if event_metrics else None
                ),
            }
        )
        if preds_override is None:
            record_scores(name, seed_val, "val", va_ws, val_scores, th)
            record_scores(name, seed_val, "test", te_ws, test_scores, th)
        return te_metrics

    # 1. Trivial baselines (only meaningful when labels exist)
    if te_ws.labels is not None:
        all_model_results["always_normal"] = {
            "runs": [
                eval_single_model(
                    "always_normal",
                    0,
                    np.zeros(len(va_ws.windows)),
                    np.zeros(len(te_ws.windows)),
                    0.0,
                    0.0,
                    preds_override=np.zeros(len(te_ws.windows), dtype=int),
                    fixed_threshold=np.inf,
                )
            ]
        }
        all_model_results["always_anomalous"] = {
            "runs": [
                eval_single_model(
                    "always_anomalous",
                    0,
                    np.ones(len(va_ws.windows)),
                    np.ones(len(te_ws.windows)),
                    0.0,
                    0.0,
                    preds_override=np.ones(len(te_ws.windows), dtype=int),
                    fixed_threshold=-np.inf,
                )
            ]
        }

    # 2. Deterministic statistical baseline: Z-score L2
    t0 = time.perf_counter()
    z_model = ZScoreL2Baseline().fit(tr_ws.windows)
    z_train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    z_val = z_model.score(va_ws.windows)
    z_test = z_model.score(te_ws.windows)
    z_inf_s = time.perf_counter() - t0
    all_model_results["zscore_l2"] = {
        "runs": [eval_single_model("zscore_l2", 0, z_val, z_test, z_train_s, z_inf_s)]
    }

    # 3. Deterministic linear reconstruction baseline: PCA
    t0 = time.perf_counter()
    pca_model = PCAReconstructionBaseline(n_components=0.95).fit(tr_ws.windows)
    pca_train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pca_val = pca_model.score(va_ws.windows)
    pca_test = pca_model.score(te_ws.windows)
    pca_inf_s = time.perf_counter() - t0
    all_model_results["pca_recon"] = {
        "runs": [eval_single_model("pca_recon", 0, pca_val, pca_test, pca_train_s, pca_inf_s)]
    }

    # 4. Multi-seed Isolation Forest
    if_runs: list[dict[str, Any]] = []
    for s in seeds:
        t0 = time.perf_counter()
        if_model = IsolationForestBaseline(n_estimators=200, random_state=s).fit(tr_ws.windows)
        if_tr_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        if_val = if_model.score(va_ws.windows)
        if_test = if_model.score(te_ws.windows)
        if_inf_s = time.perf_counter() - t0
        if_runs.append(eval_single_model("isolation_forest", s, if_val, if_test, if_tr_s, if_inf_s))
    all_model_results["isolation_forest"] = {"runs": if_runs}

    # 5. Primary method: multi-seed LSTM Autoencoder
    lstm_runs: list[dict[str, Any]] = []
    lstm_histories: dict[str, dict[str, list[float]]] = {}
    x_tr = torch.tensor(tr_ws.windows, dtype=torch.float32)
    x_va = torch.tensor(va_ws.windows, dtype=torch.float32)
    x_te = torch.tensor(te_ws.windows, dtype=torch.float32)
    val_loader = DataLoader(TensorDataset(x_va), batch_size=train_cfg["batch_size"], shuffle=False)

    for s in seeds:
        set_seed(s)
        train_loader = DataLoader(
            TensorDataset(x_tr), batch_size=train_cfg["batch_size"], shuffle=True
        )
        model = LSTMAutoencoder(
            seq_len=x_tr.shape[1],
            n_features=x_tr.shape[2],
            embedding_dim=train_cfg["embedding_dim"],
        ).to(device)
        t0 = time.perf_counter()
        hist = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=train_cfg["epochs"],
            learning_rate=train_cfg["learning_rate"],
            verbose=False,
        )
        lstm_tr_s = time.perf_counter() - t0
        lstm_histories[str(s)] = hist

        # Save only the first seed checkpoint to keep artifact directory light
        if s == seeds[0]:
            ckpt_path = out / "lstm_autoencoder_seed_first.pth"
            ensure_parent_dir(ckpt_path)
            torch.save(model.state_dict(), ckpt_path)

        t0 = time.perf_counter()
        va_err = compute_reconstruction_errors(model, x_va, device)
        te_err = compute_reconstruction_errors(model, x_te, device)
        lstm_inf_s = time.perf_counter() - t0
        lstm_runs.append(eval_single_model("lstm_ae", s, va_err, te_err, lstm_tr_s, lstm_inf_s))

    all_model_results["lstm_ae"] = {"runs": lstm_runs}
    save_json(lstm_histories, out / "lstm_train_histories.json")

    agg_keys = [
        "auroc",
        "ap",
        "precision",
        "recall",
        "f1",
        "specificity",
        "balanced_accuracy",
        "false_positives",
        "num_anomalies_predicted",
        "predicted_positive_rate",
        "score_mean",
        "score_p95",
        "event_detection_rate",
        "mean_detection_delay_samples",
        "train_seconds",
        "offline_windows_per_sec",
    ]
    summary_rows: list[dict[str, Any]] = []
    for model_name, payload in all_model_results.items():
        agg = _aggregate_seed_metrics(payload["runs"], agg_keys)
        payload["aggregate"] = agg
        row: dict[str, Any] = {"model": model_name, "n_seeds": len(payload["runs"])}
        for k in agg_keys:
            if agg[k] is not None:
                row[f"{k}_mean"] = agg[k]["mean"]
                row[f"{k}_std"] = agg[k]["std"]
            else:
                row[f"{k}_mean"] = None
                row[f"{k}_std"] = None
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(out / "metrics_summary.csv", index=False)
    pd.DataFrame(score_records).to_csv(out / "window_scores.csv", index=False)
    save_json(all_model_results, out / "metrics_summary.json")

    manifest = {
        "experiment_name": config.get("experiment_name", "unnamed"),
        "data_kind": data_cfg.get("kind", "unknown"),
        "dataset_sha256": dataset_sha256,
        "dataset_filename": csv_path.name,
        "split_hash": part.manifest["split_hash"],
        "config_hash": hash_dict(config),
        "config": config,
        "git_commit": get_git_commit(),
        "seeds": seeds,
        "device": str(device),
        "num_windows": {
            "train": len(tr_ws.windows),
            "val": len(va_ws.windows),
            "test": len(te_ws.windows),
        },
        "window_prevalence": {
            "train": float(tr_ws.labels.mean()) if tr_ws.labels is not None and len(tr_ws.labels) else None,
            "val": float(va_ws.labels.mean()) if va_ws.labels is not None and len(va_ws.labels) else None,
            "test": float(te_ws.labels.mean()) if te_ws.labels is not None and len(te_ws.labels) else None,
        },
        "total_runtime_seconds": float(time.perf_counter() - t_total_start),
        "environment": get_environment_info(),
    }
    save_json(manifest, out / "manifest.json")
    return {"manifest": manifest, "models": all_model_results}
