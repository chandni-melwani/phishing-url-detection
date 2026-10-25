"""
evaluate_models.py
==================
Evaluates trained model pipelines on a given split (Stages 4-5).

Metrics reported for every evaluation set (per AGENTS.md §3.4):
- Precision, Recall, F1
- PR-AUC  (reported alongside phishing prevalence of the evaluation set)
- ROC-AUC
- False-Negative Rate (FNR)
- False-Positive Rate (FPR)
- Confusion matrix (TP, FP, TN, FN)
- TPR at 1% FPR  (headline metric for cross-set comparison)
- Inference latency (median, p95, p99 ms per URL) and batch throughput

Threshold selection:
- Thresholds are selected on VALIDATION DATA ONLY, using the rule
  approved by the user (D3: maximize F1 on validation), before any test-set file is opened.
- Frozen thresholds are written to results/frozen/ before test evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def get_prediction_scores(pipeline: Pipeline, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Extract continuous classification scores for the positive class (phishing = 1)."""
    classifier = pipeline.named_steps.get("classifier", pipeline)
    if hasattr(classifier, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    elif hasattr(classifier, "decision_function"):
        return pipeline.decision_function(X)
    else:
        raise AttributeError(f"Classifier {type(classifier)} lacks predict_proba and decision_function")


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    rule: str = "maximize_f1_on_val",
    n_quantiles: int = 200,
) -> tuple[float, float]:
    """Select decision threshold on validation data using the approved rule.

    Parameters
    ----------
    y_true:
        Ground truth binary labels (0 or 1).
    y_score:
        Continuous prediction scores.
    rule:
        Decision rule (default 'maximize_f1_on_val' per D3 Option A).
    n_quantiles:
        Number of quantile candidates to test.

    Returns
    -------
    tuple[float, float]
        (best_threshold, best_f1)
    """
    if rule != "maximize_f1_on_val":
        raise NotImplementedError(f"Unsupported threshold rule: {rule}. Expected 'maximize_f1_on_val'")

    # Generate candidate thresholds from score percentiles + standard cutoffs
    percentiles = np.linspace(0.1, 99.9, n_quantiles)
    candidates = set(np.percentile(y_score, percentiles))
    candidates.add(0.0)
    candidates.add(0.5)

    sorted_candidates = sorted(candidates)
    best_thresh = 0.5
    best_f1 = -1.0

    for thresh in sorted_candidates:
        preds = (y_score >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = thresh

    return float(best_thresh), float(best_f1)


def tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Return the TPR at the closest FPR <= target_fpr on the empirical ROC curve.

    Per AGENTS.md §3.4: Headline metric for cross-set comparison.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid_mask = fpr <= target_fpr
    if not np.any(valid_mask):
        return 0.0
    return float(np.max(tpr[valid_mask]))


def compute_all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute all required classification and ranking metrics per AGENTS.md §3.4."""
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    total = int(len(y_true))
    positives = int(np.sum(y_true))
    negatives = total - positives
    prevalence = float(positives / total) if total > 0 else 0.0

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if positives > 0 and negatives > 0:
        pr_auc = round(float(average_precision_score(y_true, y_score)), 4)
        roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
        tpr_at_1pct = round(float(tpr_at_fpr(y_true, y_score, target_fpr=0.01)), 4)
    else:
        pr_auc = float("nan")
        roc_auc = float("nan")
        tpr_at_1pct = float("nan")

    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "total_rows": total,
        "phishing_rows": positives,
        "benign_rows": negatives,
        "phishing_prevalence": round(prevalence, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "tpr_at_1pct_fpr": tpr_at_1pct,
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        },
    }


def measure_inference_latency(
    pipeline: Pipeline,
    X: pd.DataFrame,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Measure single-URL inference latency and batch throughput.

    Simulates realistic per-URL inference in an inline security gateway/analyzer.
    """
    np.random.seed(seed)
    sample_size = min(n_samples, len(X))
    sample_indices = np.random.choice(len(X), size=sample_size, replace=False)

    # Warmup
    warmup_row = X.iloc[[sample_indices[0]]]
    _ = get_prediction_scores(pipeline, warmup_row)

    latencies_ms: list[float] = []
    for idx in sample_indices:
        single_row = X.iloc[[idx]]
        t0 = time.perf_counter()
        _ = get_prediction_scores(pipeline, single_row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch throughput test on 1,000 URLs
    batch_X = X.iloc[sample_indices]
    t_batch_start = time.perf_counter()
    _ = get_prediction_scores(pipeline, batch_X)
    batch_elapsed = time.perf_counter() - t_batch_start
    throughput = sample_size / batch_elapsed if batch_elapsed > 0 else 0.0

    return {
        "latency_median_ms": round(float(np.median(latencies_ms)), 4),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "throughput_urls_per_sec": round(float(throughput), 1),
    }


def freeze_threshold(
    model_name: str,
    experiment_id: str,
    threshold: float,
    metrics: dict[str, Any],
    frozen_dir: Path,
) -> Path:
    """Write frozen threshold record to results/frozen/ before test evaluation."""
    frozen_dir = Path(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    out_path = frozen_dir / f"{experiment_id}_{model_name}_threshold.json"

    record = {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "frozen_threshold": round(float(threshold), 6),
        "validation_metrics": metrics,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return out_path


def evaluate_on_split(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    threshold: float | None = None,
    split_name: str = "val",
    threshold_rule: str = "maximize_f1_on_val",
) -> dict[str, Any]:
    """Evaluate pipeline on a dataset split, optionally tuning threshold if None."""
    y_arr = np.asarray(y)
    scores = get_prediction_scores(pipeline, X)

    if threshold is None:
        threshold, _ = select_threshold(y_arr, scores, rule=threshold_rule)

    metrics = compute_all_metrics(y_arr, scores, threshold)
    latency_info = measure_inference_latency(pipeline, X)

    metrics["split_name"] = split_name
    metrics.update(latency_info)
    return metrics

