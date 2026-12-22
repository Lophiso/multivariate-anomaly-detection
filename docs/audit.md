# Repository Audit

Audit conducted on branch `research-artifact-v2` starting from commit `9bd222b9506710a874139871a8ed94804306de33`.

## Summary of Issues Found

| ID | Severity | Area | Issue | Remediation |
| :--- | :--- | :--- | :--- | :--- |
| A1 | Critical | Data leakage | `normalize_features()` fit `MinMaxScaler`/`StandardScaler` on the **entire** dataset (including validation/test rows) and discarded the fitted scaler. | Split chronologically (or by recording/group) **before** windowing; fit scaler exclusively on training rows; persist scaler parameters & feature order; transform val/test without refitting. |
| A2 | Critical | Evaluation leakage | `run_evaluation()` evaluated on the **same CSV** used for training when `labeled_csv` was absent, and `choose_threshold()` tuned the ROC threshold (Youden's J) directly on the test/evaluation labels. | Enforce disjoint `train`, `val`, and `test` partitions with saved split manifests and disjointness assertions. Calibrate thresholds **exclusively** on `val`; lock threshold before scoring `test`. |
| A3 | High | Temporal integrity | `prepare_windows_from_csv()` filtered `labels == normal_label` and reset the index **before** windowing, which would concatenate disconnected normal segments into artificial temporal sequences. | Build windows only within contiguous normal segments (or within contiguous recording/partition boundaries) without bridging gaps. |
| A4 | High | Missing validation & baselines | No validation loss was tracked; no trivial or statistical/classical baselines existed to contextualize LSTM AE performance. | Add validation loader loss tracking, trivial baselines (always-normal, always-anomalous), Z-score statistical score, PCA reconstruction error, and Isolation Forest on identical splits. |
| A5 | High | Metric & threshold correctness | Only precision, recall, F1, and ROC-AUC were reported. High positive prevalence (92.3% in legacy output) made F1 misleading. `roc_curve` threshold equality (`>=` vs `>`) was misaligned with `(errors > threshold)`. | Report AUROC, average precision (**AP**), precision, recall, F1, specificity, balanced accuracy, confusion matrix, prevalence, FP count, and (where episodes exist) event-level detection & delay. Align prediction rule cleanly. |
| A6 | Medium | Reproducibility & provenance | No run manifest (commit, dataset SHA-256, split hash, config hash, seed, versions, hardware, timing). Single seed only. `torch.load` lacked `weights_only=True`. | Write structured run manifests per run, support multi-seed sweeps (`42..46`), use `torch.load(..., weights_only=True)` with CPU-compatible defaults, and batch inference scoring. |
| A7 | Medium | Data validation | `data_loader.py` did not validate schema, missing/non-finite values, timestamp monotonicity, duplicates, or insufficient data for windowing. | Add explicit validation checks with clear errors and documented single-class / missing-label handling. |
| A8 | Medium | Code hygiene & isolation | `src/src_llm_anomaly_explainer_Version1.py` has a broken relative import, simulated scores, and pulls `openai` into core `requirements.txt`. Notebooks hardcode Windows paths and duplicate logic. | Separate optional dependencies; document LLM explainer as experimental and out-of-core; keep legacy notebooks untouched for provenance with clear status notes. |
| A9 | Low | Documentation integrity | `README.md` contained illustrative placeholder metrics (`ROC-AUC: 0.91`, `F1: 0.84`) contradicting the legacy notebook (`ROC-AUC: 0.561`). | Replace placeholders with exact, traceable results and clearly separate unlabeled real-telemetry findings from synthetic smoke-test results. |

## Scope Boundaries

- **What this repository demonstrates:** A leak-free, reproducible, CPU-compatible experimental framework for multivariate time-series anomaly detection using an LSTM autoencoder and classical baselines, tested on (a) the recovered *unlabeled* 27.3 s telemetry recording for unsupervised behavior and (b) a deterministic *synthetic* labeled benchmark for end-to-end supervised verification.
- **What this repository does NOT demonstrate:** Peer-reviewed novelty, real-world supervised detection accuracy on the original labeled dataset (which is missing), real-time deployment latency, or cross-vehicle/cross-environment generalization.
