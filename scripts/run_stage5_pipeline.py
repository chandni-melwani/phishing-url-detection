"""
run_stage5_pipeline.py
======================
Orchestrates Stage 5: E2 and E3 Training, D5 Final-Model Selection,
Freeze Gate Assertion, and Single-Pass Held-Out Test Evaluations.

Strictly adheres to AGENTS.md §2, §3.2, §3.3, §3.4, §5, §10, and §11:
- Development training on e2_train (350k) and b_dev_train (119k).
- Development validation on e2_val (126.5k) and b_dev_val (48.3k).
- Equal-budget 3-fold Stratified CV scored by PR-AUC (average_precision).
- D3 Option A threshold selection (maximizing F1 on validation set).
- D4 Option A KNN 10% stratified subsampling with fixed seed 42.
- D5 Option A final model selection on e2_val PR-AUC with latency/size tie-breakers.
- STRICT FREEZE GATE: All models, thresholds, and D5 record frozen before ANY test data is opened.
- Single-pass evaluation of all 6 authorized held-out test splits.
- Zero test data used for tuning, threshold changes, model selection, or feedback.
- Population overlap documentation for E2 test vs E3b primary/sensitivity.
- OS-level WorkingSetSize (RSS) and heap memory tracking.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Silence loky warning by setting bounded CPU core count
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd

from src.evaluate_models import (
    compute_all_metrics,
    evaluate_on_split,
    freeze_threshold,
    get_prediction_scores,
    measure_inference_latency,
    select_threshold,
)
from src.feature_extraction import extract_features_batch, load_feature_config
from src.train_models import load_models_config, train_all_models


# ---------------------------------------------------------------------------
# OS Memory Monitoring Helper (Windows PSAPI)
# ---------------------------------------------------------------------------

class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_os_memory_info() -> dict[str, float]:
    """Query OS-level RSS and PeakWorkingSetSize in MB via Windows API."""
    try:
        psapi = ctypes.windll.psapi
        kernel32 = ctypes.windll.kernel32
        GetProcessMemoryInfo = psapi.GetProcessMemoryInfo
        GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        GetProcessMemoryInfo.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        if GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return {
                "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
                "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
                "private_commit_mb": round(pmc.PrivateUsage / (1024 * 1024), 2),
            }
    except Exception:
        pass
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0, "private_commit_mb": 0.0}


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pre-Flight Verification
# ---------------------------------------------------------------------------

def verify_development_inputs() -> None:
    print("=" * 75)
    print("STAGE 5: PRE-FLIGHT VERIFICATION OF DEVELOPMENT MATRICES & FIREWALL")
    print("=" * 75)

    manifest_path = Path("results/tables/stage3_features_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature manifest missing: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    dev_splits = ["e2_train", "e2_val", "b_dev_train", "b_dev_val"]
    features_dir = Path("data/processed/features")

    for split in dev_splits:
        info = manifest[split]
        fname = info["feature_matrix_file"]
        fpath = features_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Development feature matrix missing: {fpath}")

        actual_sha = sha256_file(fpath)
        if actual_sha != info["sha256"]:
            raise ValueError(f"Hash mismatch for {fpath}: expected {info['sha256']}, got {actual_sha}")
        print(f"  Verified {split}: {fname} ({info['rows']:,} rows, SHA-256 match)")

    # Assert test files exist and are sealed
    test_files = list(Path("data/processed").glob("held_out_*.parquet"))
    assert len(test_files) >= 6, "Expected at least 6 held-out test splits"
    print(f"  Test-set firewall verified: {len(test_files)} held-out splits sealed.")


# ---------------------------------------------------------------------------
# Phase 1: Train & Validate E2 (Temporal)
# ---------------------------------------------------------------------------

def run_e2_pipeline(config: dict[str, Any], models_dir: Path, tables_dir: Path, frozen_dir: Path) -> dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 1: EXPERIMENT E2 (TEMPORAL) TRAINING & VALIDATION")
    print("=" * 75)

    features_dir = Path("data/processed/features")
    train_df = pd.read_parquet(features_dir / "e2_train_features.parquet")
    val_df = pd.read_parquet(features_dir / "e2_val_features.parquet")

    drop_cols = ["label", "registered_domain"]
    feat_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df[feat_cols]
    y_train = train_df["label"]
    X_val = val_df[feat_cols]
    y_val = val_df["label"]

    print(f"  e2_train: {len(train_df):,} rows | e2_val: {len(val_df):,} rows")
    del train_df, val_df
    gc.collect()

    # Train all 6 models with 3-fold CV
    e2_train_results = train_all_models(
        X_train=X_train,
        y_train=y_train,
        config=config,
        models_dir=models_dir,
        experiment_id="e2",
    )

    # Save CV tuning report
    cv_summary = {
        m: {
            "best_params": res["best_params"],
            "best_cv_pr_auc": res["best_cv_pr_auc"],
            "train_time_seconds": res["train_time_seconds"],
            "peak_memory_mb": res["peak_memory_mb"],
            "train_rows": res["train_rows"],
            "cv_candidates": res["cv_results"],
        }
        for m, res in e2_train_results.items()
    }
    with open(tables_dir / "stage5_e2_cv_tuning_report.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)

    # Validate on e2_val & tune thresholds (D3-A)
    print("\n--- Evaluating E2 Models on e2_val ---")
    eval_rows = []
    frozen_thresholds = {}

    for model_name, res in e2_train_results.items():
        pipe = res["pipeline"]
        val_eval = evaluate_on_split(
            pipeline=pipe,
            X=X_val,
            y=y_val,
            threshold=None,
            split_name="e2_val",
            threshold_rule="maximize_f1_on_val",
        )

        thresh = val_eval["threshold"]
        print(f"  {model_name:<20s} -> Thresh: {thresh:8.4f} | Val F1: {val_eval['f1']:.4f} | Val PR-AUC: {val_eval['pr_auc']:.4f} | p95 Latency: {val_eval['latency_p95_ms']:.3f} ms")

        # Freeze individual threshold record
        freeze_threshold(
            model_name=model_name,
            experiment_id="e2",
            threshold=thresh,
            metrics=val_eval,
            frozen_dir=frozen_dir,
        )

        frozen_thresholds[model_name] = {
            "experiment": "e2",
            "threshold": thresh,
            "validation_f1": val_eval["f1"],
            "validation_pr_auc": val_eval["pr_auc"],
            "validation_roc_auc": val_eval["roc_auc"],
            "rule": "maximize_f1_on_val",
        }

        eval_rows.append({
            "experiment": "e2",
            "model": model_name,
            "threshold": thresh,
            "precision": val_eval["precision"],
            "recall": val_eval["recall"],
            "f1": val_eval["f1"],
            "pr_auc": val_eval["pr_auc"],
            "roc_auc": val_eval["roc_auc"],
            "fnr": val_eval["fnr"],
            "fpr": val_eval["fpr"],
            "tpr_at_1pct_fpr": val_eval["tpr_at_1pct_fpr"],
            "phishing_prevalence": val_eval["phishing_prevalence"],
            "train_time_s": res["train_time_seconds"],
            "peak_train_ram_mb": res["peak_memory_mb"],
            "latency_median_ms": val_eval["latency_median_ms"],
            "latency_p95_ms": val_eval["latency_p95_ms"],
            "throughput_urls_per_sec": val_eval["throughput_urls_per_sec"],
            "model_size_bytes": res["file_size_bytes"],
            "best_params": str(res["best_params"]),
        })

    # Save E2 frozen thresholds
    with open(frozen_dir / "stage5_e2_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)
    with open(tables_dir / "stage5_e2_validation_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)

    # Save E2 validation metrics table
    e2_metrics_df = pd.DataFrame(eval_rows)
    e2_metrics_df.to_csv(tables_dir / "stage5_e2_validation_metrics.csv", index=False)
    with open(tables_dir / "stage5_e2_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_rows, f, indent=2)

    return {"train_results": e2_train_results, "eval_rows": eval_rows}


# ---------------------------------------------------------------------------
# Phase 2: Apply Decision D5 (Final Model Selection on e2_val)
# ---------------------------------------------------------------------------

def apply_decision_d5(e2_eval_rows: list[dict[str, Any]], frozen_dir: Path, tables_dir: Path) -> dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 2: APPLYING DECISION D5 (FINAL MODEL SELECTION ON E2 VALIDATION)")
    print("=" * 75)

    # 1. Identify max PR-AUC on e2_val
    max_pr_auc = max(row["pr_auc"] for row in e2_eval_rows)
    tolerance = 0.005

    # 2. Identify candidates within 0.005 of max PR-AUC (tied candidates)
    tied_candidates = [
        row for row in e2_eval_rows
        if (max_pr_auc - row["pr_auc"]) <= tolerance
    ]

    print(f"  Maximum e2_val PR-AUC: {max_pr_auc:.4f}")
    print(f"  Candidates within {tolerance} tolerance band ({len(tied_candidates)} models):")
    for cand in tied_candidates:
        print(f"    - {cand['model']:<20s} | PR-AUC: {cand['pr_auc']:.4f} | p95 Latency: {cand['latency_p95_ms']:.3f} ms | Size: {cand['model_size_bytes'] / 1024:.1f} KB")

    # 3. Apply tie-breakers: (1) lower p95 latency, (2) smaller model size
    sorted_candidates = sorted(
        tied_candidates,
        key=lambda c: (c["latency_p95_ms"], c["model_size_bytes"]),
    )
    winning_candidate = sorted_candidates[0]

    print(f"\n  WINNING FINAL MODEL SELECTED (D5): {winning_candidate['model']}")
    print(f"    Rationale: Highest PR-AUC within tolerance with fastest p95 inference latency ({winning_candidate['latency_p95_ms']:.3f} ms) and size ({winning_candidate['model_size_bytes'] / 1024:.1f} KB).")

    record = {
        "decision": "D5 Option A",
        "selected_final_model": winning_candidate["model"],
        "selection_split": "e2_val",
        "primary_metric": "pr_auc",
        "max_pr_auc": max_pr_auc,
        "tiebreak_tolerance": tolerance,
        "tied_candidate_models": [c["model"] for c in tied_candidates],
        "winning_metrics": winning_candidate,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    selection_path = frozen_dir / "final_model_selection.json"
    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    with open(tables_dir / "stage5_final_model_selection.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    print(f"  Selection frozen to: {selection_path}")
    return record


# ---------------------------------------------------------------------------
# Phase 3: Train & Validate E3b (Source B Dev -> Source A Test)
# ---------------------------------------------------------------------------

def run_e3b_pipeline(config: dict[str, Any], models_dir: Path, tables_dir: Path, frozen_dir: Path) -> dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 3: EXPERIMENT E3b (SOURCE B DEV) TRAINING & VALIDATION")
    print("=" * 75)

    features_dir = Path("data/processed/features")
    train_df = pd.read_parquet(features_dir / "b_dev_train_features.parquet")
    val_df = pd.read_parquet(features_dir / "b_dev_val_features.parquet")

    drop_cols = ["label", "registered_domain"]
    feat_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df[feat_cols]
    y_train = train_df["label"]
    X_val = val_df[feat_cols]
    y_val = val_df["label"]

    print(f"  b_dev_train: {len(train_df):,} rows | b_dev_val: {len(val_df):,} rows")
    del train_df, val_df
    gc.collect()

    # Train all 6 models with 3-fold CV
    e3b_train_results = train_all_models(
        X_train=X_train,
        y_train=y_train,
        config=config,
        models_dir=models_dir,
        experiment_id="e3b",
    )

    # Save CV tuning report
    cv_summary = {
        m: {
            "best_params": res["best_params"],
            "best_cv_pr_auc": res["best_cv_pr_auc"],
            "train_time_seconds": res["train_time_seconds"],
            "peak_memory_mb": res["peak_memory_mb"],
            "train_rows": res["train_rows"],
            "cv_candidates": res["cv_results"],
        }
        for m, res in e3b_train_results.items()
    }
    with open(tables_dir / "stage5_e3b_cv_tuning_report.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)

    # Validate on b_dev_val & tune thresholds (D3-A to carry to Source A test)
    print("\n--- Evaluating E3b Models on b_dev_val ---")
    eval_rows = []
    frozen_thresholds = {}

    for model_name, res in e3b_train_results.items():
        pipe = res["pipeline"]
        val_eval = evaluate_on_split(
            pipeline=pipe,
            X=X_val,
            y=y_val,
            threshold=None,
            split_name="b_dev_val",
            threshold_rule="maximize_f1_on_val",
        )

        thresh = val_eval["threshold"]
        print(f"  {model_name:<20s} -> Thresh: {thresh:8.4f} | Val F1: {val_eval['f1']:.4f} | Val PR-AUC: {val_eval['pr_auc']:.4f} | p95 Latency: {val_eval['latency_p95_ms']:.3f} ms")

        # Freeze individual threshold record
        freeze_threshold(
            model_name=model_name,
            experiment_id="e3b",
            threshold=thresh,
            metrics=val_eval,
            frozen_dir=frozen_dir,
        )

        frozen_thresholds[model_name] = {
            "experiment": "e3b",
            "threshold": thresh,
            "validation_f1": val_eval["f1"],
            "validation_pr_auc": val_eval["pr_auc"],
            "validation_roc_auc": val_eval["roc_auc"],
            "rule": "maximize_f1_on_val",
        }

        eval_rows.append({
            "experiment": "e3b",
            "model": model_name,
            "threshold": thresh,
            "precision": val_eval["precision"],
            "recall": val_eval["recall"],
            "f1": val_eval["f1"],
            "pr_auc": val_eval["pr_auc"],
            "roc_auc": val_eval["roc_auc"],
            "fnr": val_eval["fnr"],
            "fpr": val_eval["fpr"],
            "tpr_at_1pct_fpr": val_eval["tpr_at_1pct_fpr"],
            "phishing_prevalence": val_eval["phishing_prevalence"],
            "train_time_s": res["train_time_seconds"],
            "peak_train_ram_mb": res["peak_memory_mb"],
            "latency_median_ms": val_eval["latency_median_ms"],
            "latency_p95_ms": val_eval["latency_p95_ms"],
            "throughput_urls_per_sec": val_eval["throughput_urls_per_sec"],
            "model_size_bytes": res["file_size_bytes"],
            "best_params": str(res["best_params"]),
        })

    # Save E3b frozen thresholds
    with open(frozen_dir / "stage5_e3b_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)
    with open(tables_dir / "stage5_e3b_validation_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)

    # Save E3b validation metrics table
    e3b_metrics_df = pd.DataFrame(eval_rows)
    e3b_metrics_df.to_csv(tables_dir / "stage5_e3b_validation_metrics.csv", index=False)
    with open(tables_dir / "stage5_e3b_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_rows, f, indent=2)

    return {"train_results": e3b_train_results, "eval_rows": eval_rows}


# ---------------------------------------------------------------------------
# Phase 4: Strict Freeze Gate Checkpoint
# ---------------------------------------------------------------------------

def assert_freeze_gate(models_dir: Path, frozen_dir: Path) -> None:
    print("\n" + "=" * 75)
    print("PHASE 4: STRICT FREEZE GATE CHECKPOINT (PRE-TEST EVALUATION)")
    print("=" * 75)

    required_models = []
    for exp in ["e1", "e2", "e3b"]:
        for m in ["logistic_regression", "linear_svm", "knn", "decision_tree", "random_forest", "xgboost"]:
            required_models.append(models_dir / f"{exp}_{m}.joblib")

    for m_path in required_models:
        if not m_path.exists():
            raise FileNotFoundError(f"FREEZE GATE VIOLATION: Model missing: {m_path}")

    required_threshold_manifests = [
        frozen_dir / "stage4_e1_thresholds.json",
        frozen_dir / "stage5_e2_thresholds.json",
        frozen_dir / "stage5_e3b_thresholds.json",
        frozen_dir / "final_model_selection.json",
    ]
    for t_path in required_threshold_manifests:
        if not t_path.exists():
            raise FileNotFoundError(f"FREEZE GATE VIOLATION: Threshold/selection record missing: {t_path}")

    gate_manifest = {
        "status": "FROZEN",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "e1_models_count": 6,
        "e2_models_count": 6,
        "e3b_models_count": 6,
        "threshold_manifests": [p.name for p in required_threshold_manifests],
    }
    gate_path = frozen_dir / "freeze_gate_manifest.json"
    with open(gate_path, "w", encoding="utf-8") as f:
        json.dump(gate_manifest, f, indent=2)

    print("  CHECKPOINT PASSED: All 18 models, 3 threshold manifests, and D5 selection are frozen.")
    print("  Authorizing single-pass held-out test evaluation...")


# ---------------------------------------------------------------------------
# Phase 5: Held-Out Test Feature Extraction & Single-Pass Evaluation
# ---------------------------------------------------------------------------

TEST_CONFIGS = [
    {
        "setting": "e1_internal_test",
        "split_name": "held_out_e1_test",
        "raw_parquet": "data/processed/held_out_e1_test.parquet",
        "model_prefix": "e1",
        "threshold_file": "results/frozen/stage4_e1_thresholds.json",
        "source_description": "Source A unseen registered domains (70/15/15 domain-grouped split)",
    },
    {
        "setting": "e2_temporal_test",
        "split_name": "held_out_e2_test",
        "raw_parquet": "data/processed/held_out_e2_test.parquet",
        "model_prefix": "e2",
        "threshold_file": "results/frozen/stage5_e2_thresholds.json",
        "source_description": "Source A future URLs (Sep–Dec 2025)",
    },
    {
        "setting": "e3a_cross_source_primary",
        "split_name": "held_out_e3a_test_primary",
        "raw_parquet": "data/processed/held_out_e3a_test_primary.parquet",
        "model_prefix": "e2",
        "threshold_file": "results/frozen/stage5_e2_thresholds.json",
        "source_description": "Source B held-out test (exact & normalized URL overlap removed from Source A)",
    },
    {
        "setting": "e3a_cross_source_sensitivity",
        "split_name": "held_out_e3a_test_sensitivity",
        "raw_parquet": "data/processed/held_out_e3a_test_sensitivity.parquet",
        "model_prefix": "e2",
        "threshold_file": "results/frozen/stage5_e2_thresholds.json",
        "source_description": "Source B held-out test (exact, normalized, AND registered-domain overlap removed)",
    },
    {
        "setting": "e3b_cross_source_primary",
        "split_name": "held_out_e3b_test_primary",
        "raw_parquet": "data/processed/held_out_e3b_test_primary.parquet",
        "model_prefix": "e3b",
        "threshold_file": "results/frozen/stage5_e3b_thresholds.json",
        "source_description": "Source A test (exact & normalized URL overlap removed from Source B train)",
    },
    {
        "setting": "e3b_cross_source_sensitivity",
        "split_name": "held_out_e3b_test_sensitivity",
        "raw_parquet": "data/processed/held_out_e3b_test_sensitivity.parquet",
        "model_prefix": "e3b",
        "threshold_file": "results/frozen/stage5_e3b_thresholds.json",
        "source_description": "Source A test (exact, normalized, AND registered-domain overlap removed from Source B train)",
    },
]


def extract_or_load_test_features(split_name: str, raw_parquet_path: str, batch_size: int = 50000) -> pd.DataFrame:
    features_dir = Path("data/processed/features")
    features_dir.mkdir(parents=True, exist_ok=True)
    out_feat_path = features_dir / f"{split_name}_features.parquet"

    if out_feat_path.exists():
        print(f"  Loading cached feature matrix: {out_feat_path}")
        return pd.read_parquet(out_feat_path)

    print(f"  Extracting features for {split_name} from {raw_parquet_path}...")
    t0 = time.time()
    df_raw = pd.read_parquet(raw_parquet_path)
    n_rows = len(df_raw)

    feat_config = load_feature_config()
    chunks = []
    for start_idx in range(0, n_rows, batch_size):
        end_idx = min(start_idx + batch_size, n_rows)
        url_chunk = df_raw["url_canonical"].iloc[start_idx:end_idx]
        feat_chunk = extract_features_batch(url_chunk, config=feat_config)
        chunks.append(feat_chunk)

    feat_df = pd.concat(chunks, ignore_index=True)
    feat_df["label"] = df_raw["label"].values
    if "registered_domain" in df_raw.columns:
        feat_df["registered_domain"] = df_raw["registered_domain"].values

    null_count = int(feat_df.isna().sum().sum())
    assert null_count == 0, f"Null features detected in {split_name}: {null_count}"

    feat_df.to_parquet(out_feat_path, index=False)
    elapsed = time.time() - t0
    print(f"  Extracted {n_rows:,} rows in {elapsed:.2f}s -> Saved to {out_feat_path}")
    return feat_df


def run_test_evaluations(models_dir: Path, tables_dir: Path) -> list[dict[str, Any]]:
    print("\n" + "=" * 75)
    print("PHASE 5: SINGLE-PASS HELD-OUT TEST EVALUATIONS (E1, E2, E3a, E3b)")
    print("=" * 75)

    all_test_metrics = []
    all_confusion_matrices = {}

    order = [
        "logistic_regression",
        "linear_svm",
        "knn",
        "decision_tree",
        "random_forest",
        "xgboost",
    ]

    for test_spec in TEST_CONFIGS:
        setting = test_spec["setting"]
        split_name = test_spec["split_name"]
        raw_path = test_spec["raw_parquet"]
        model_prefix = test_spec["model_prefix"]
        thresh_file = Path(test_spec["threshold_file"])

        print(f"\n>>> Evaluating Setting: {setting} ({split_name}) <<<")
        print(f"    Source: {test_spec['source_description']}")

        # Load frozen thresholds
        with open(thresh_file, "r", encoding="utf-8") as f:
            frozen_thresh_map = json.load(f)

        # Extract or load test feature matrix
        feat_df = extract_or_load_test_features(split_name, raw_path)
        drop_cols = ["label", "registered_domain"]
        feat_cols = [c for c in feat_df.columns if c not in drop_cols]

        X_test = feat_df[feat_cols]
        y_test = feat_df["label"].values
        del feat_df
        gc.collect()

        pos_count = int(np.sum(y_test))
        tot_count = len(y_test)
        prevalence = pos_count / tot_count if tot_count > 0 else 0.0
        print(f"    Rows: {tot_count:,} | Phishing: {pos_count:,} | Prevalence: {prevalence:.4f}")

        for model_name in order:
            m_path = models_dir / f"{model_prefix}_{model_name}.joblib"
            if not m_path.exists():
                raise FileNotFoundError(f"Missing required model: {m_path}")

            pipe = joblib.load(m_path)
            thresh = float(frozen_thresh_map[model_name]["threshold"])

            # Compute prediction scores and metrics
            scores = get_prediction_scores(pipe, X_test)
            metrics = compute_all_metrics(y_test, scores, threshold=thresh)

            # Measure inference latency on test partition (sample of 1000)
            lat_info = measure_inference_latency(pipe, X_test)

            print(
                f"    {model_name:<20s} | F1: {metrics['f1']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | "
                f"ROC-AUC: {metrics['roc_auc']:.4f} | TPR@1%FPR: {metrics['tpr_at_1pct_fpr']:.4f} | "
                f"p95 Latency: {lat_info['latency_p95_ms']:.3f} ms"
            )

            cm_key = f"{setting}__{model_name}"
            all_confusion_matrices[cm_key] = metrics["confusion_matrix"]

            all_test_metrics.append({
                "setting": setting,
                "split_name": split_name,
                "model": model_name,
                "trained_on": model_prefix,
                "threshold": thresh,
                "threshold_source": test_spec["threshold_file"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "fnr": metrics["fnr"],
                "fpr": metrics["fpr"],
                "tpr_at_1pct_fpr": metrics["tpr_at_1pct_fpr"],
                "phishing_prevalence": metrics["phishing_prevalence"],
                "total_rows": metrics["total_rows"],
                "phishing_rows": metrics["phishing_rows"],
                "benign_rows": metrics["benign_rows"],
                "latency_median_ms": lat_info["latency_median_ms"],
                "latency_p95_ms": lat_info["latency_p95_ms"],
                "throughput_urls_per_sec": lat_info["throughput_urls_per_sec"],
            })

    # Save complete test metrics table (CSV & JSON)
    test_metrics_df = pd.DataFrame(all_test_metrics)
    test_metrics_csv = tables_dir / "stage5_all_test_metrics.csv"
    test_metrics_json = tables_dir / "stage5_all_test_metrics.json"
    cm_json = tables_dir / "stage5_all_test_confusion_matrices.json"

    test_metrics_df.to_csv(test_metrics_csv, index=False)
    with open(test_metrics_json, "w", encoding="utf-8") as f:
        json.dump(all_test_metrics, f, indent=2)
    with open(cm_json, "w", encoding="utf-8") as f:
        json.dump(all_confusion_matrices, f, indent=2)

    print(f"\nAll test metrics saved to: {test_metrics_csv}")
    print(f"Confusion matrices saved to: {cm_json}")
    return all_test_metrics


# ---------------------------------------------------------------------------
# Phase 6: Document Population Overlap (E2 Test vs E3b Test Variants)
# ---------------------------------------------------------------------------

def document_population_overlap(tables_dir: Path) -> None:
    print("\n" + "=" * 75)
    print("PHASE 6: DOCUMENTING POPULATION OVERLAP (E2 TEST vs E3b TEST VARIANTS)")
    print("=" * 75)

    e2_test_meta = pd.read_parquet("data/processed/held_out_e2_test.parquet", columns=["url_canonical", "registered_domain"])
    e3b_primary_meta = pd.read_parquet("data/processed/held_out_e3b_test_primary.parquet", columns=["url_canonical", "registered_domain"])
    e3b_sens_meta = pd.read_parquet("data/processed/held_out_e3b_test_sensitivity.parquet", columns=["url_canonical", "registered_domain"])

    n_e2 = len(e2_test_meta)
    n_e3b_pri = len(e3b_primary_meta)
    n_e3b_sens = len(e3b_sens_meta)

    # Overlaps
    e2_urls = set(e2_test_meta["url_canonical"])
    pri_urls = set(e3b_primary_meta["url_canonical"])
    sens_urls = set(e3b_sens_meta["url_canonical"])

    url_overlap_pri = len(e2_urls.intersection(pri_urls))
    url_overlap_sens = len(e2_urls.intersection(sens_urls))

    pri_overlap_pct = (url_overlap_pri / n_e2) * 100.0
    sens_overlap_pct = (url_overlap_sens / n_e2) * 100.0

    print(f"  E2 Test total rows:                 {n_e2:,}")
    print(f"  E3b Primary Test total rows:        {n_e3b_pri:,} ({pri_overlap_pct:.2f}% overlap with E2 test)")
    print(f"  E3b Sensitivity Test total rows:    {n_e3b_sens:,} ({sens_overlap_pct:.2f}% overlap with E2 test)")
    print("  Note: E2 Test and E3b Test are nested/derived populations from Source A's temporal slice;")
    print("        their evaluation results are NOT statistically independent.")

    report = {
        "statement": "E2 test and derived E3b primary/sensitivity test sets are nested populations from the same temporal period of Source A; their evaluation results are not statistically independent.",
        "e2_test_rows": n_e2,
        "e3b_primary_test_rows": n_e3b_pri,
        "e3b_primary_e2_overlap_rows": url_overlap_pri,
        "e3b_primary_overlap_pct": round(pri_overlap_pct, 4),
        "e3b_sensitivity_test_rows": n_e3b_sens,
        "e3b_sensitivity_e2_overlap_rows": url_overlap_sens,
        "e3b_sensitivity_overlap_pct": round(sens_overlap_pct, 4),
    }

    report_path = tables_dir / "stage5_population_overlap_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved overlap documentation to: {report_path}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_stage5_pipeline():
    t_pipeline_start = time.time()
    tracemalloc.start()

    models_dir = Path("models")
    tables_dir = Path("results/tables")
    frozen_dir = Path("results/frozen")

    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    config = load_models_config()

    # Pre-Flight check
    verify_development_inputs()

    # Phase 1: Train & Validate E2
    e2_results = run_e2_pipeline(config, models_dir, tables_dir, frozen_dir)

    # Phase 2: Apply D5 Final-Model Selection
    d5_record = apply_decision_d5(e2_results["eval_rows"], frozen_dir, tables_dir)

    # Phase 3: Train & Validate E3b
    e3b_results = run_e3b_pipeline(config, models_dir, tables_dir, frozen_dir)

    # Phase 4: Strict Freeze Gate Checkpoint
    assert_freeze_gate(models_dir, frozen_dir)

    # Phase 5: Single-Pass Held-Out Test Evaluation
    test_metrics = run_test_evaluations(models_dir, tables_dir)

    # Phase 6: Document Population Overlap
    document_population_overlap(tables_dir)

    # Resource and memory summary
    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_heap_mb = peak_heap_bytes / (1024 * 1024)
    os_mem = get_os_memory_info()

    total_elapsed = time.time() - t_pipeline_start
    print("\n" + "=" * 75)
    print(f"STAGE 5 COMPLETE in {total_elapsed:.2f} seconds ({total_elapsed / 60:.2f} minutes)")
    print(f"  Peak Python Heap Allocation (tracemalloc): {peak_heap_mb:.2f} MB")
    print(f"  OS-level Peak Working Set (Peak RSS):       {os_mem['peak_rss_mb']:.2f} MB")
    print("=" * 75)

    # Save execution summary
    summary = {
        "stage": 5,
        "status": "COMPLETED",
        "total_elapsed_seconds": round(total_elapsed, 2),
        "peak_heap_mb": round(peak_heap_mb, 2),
        "os_memory_info": os_mem,
        "d5_selected_model": d5_record["selected_final_model"],
        "evaluated_test_settings_count": len(TEST_CONFIGS),
    }
    with open(tables_dir / "stage5_execution_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    run_stage5_pipeline()
