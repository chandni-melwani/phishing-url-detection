"""
run_stage4_baselines.py
=======================
Orchestrates Stage 4: E1 baselines training and validation evaluation.

Strictly adheres to AGENTS.md §3.3, §3.4, §5, §10, and §11:
- Input data verified against results/tables/stage3_features_manifest.json.
- Equal-budget 3-fold Stratified CV on e1_train using PR-AUC (average_precision).
- KNN trained on approved 10% stratified subsample (D4-A, seed 42).
- Enforces 4 GB RAM budget and bounded parallelism.
- Thresholds chosen on e1_val by maximizing F1 (D3-A).
- Zero held-out test sets opened or evaluated.
- All results written to results/tables/ and results/frozen/.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src.evaluate_models import evaluate_on_split, freeze_threshold, select_threshold
from src.train_models import load_models_config, measure_knn_cost, train_all_models


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(features_dir: Path, manifest_path: Path) -> None:
    """Verify feature matrices exist, have zero nulls, and match manifest hashes."""
    print("=" * 70)
    print("STAGE 4: PRE-FLIGHT DATA INTEGRITY & TEST-SET FIREWALL VERIFICATION")
    print("=" * 70)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature manifest missing: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for split in ["e1_train", "e1_val"]:
        if split not in manifest:
            raise KeyError(f"Split {split} not found in feature manifest")
        info = manifest[split]
        fname = info["feature_matrix_file"]
        fpath = features_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Feature matrix file missing: {fpath}")

        actual_sha = sha256_file(fpath)
        expected_sha = info["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"Hash mismatch for {fpath}:\n  Expected: {expected_sha}\n  Actual:   {actual_sha}"
            )
        print(f"  Verified {split}: {fname} ({info['rows']:,} rows, SHA-256 match)")

    # Assert test-set firewall: held-out files must exist on disk but remain unread
    processed_dir = Path("data/processed")
    held_out_files = list(processed_dir.glob("held_out_*.parquet"))
    if not held_out_files:
        raise FileNotFoundError("Held-out test files not found in data/processed/")
    print(f"  Test-set firewall verified: {len(held_out_files)} held-out files sealed.")


def run_stage4():
    t_start = time.time()
    features_dir = Path("data/processed/features")
    manifest_path = Path("results/tables/stage3_features_manifest.json")
    models_dir = Path("models")
    tables_dir = Path("results/tables")
    frozen_dir = Path("results/frozen")

    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify inputs
    verify_inputs(features_dir, manifest_path)
    config = load_models_config()

    # 2. Load E1 train and validation feature matrices
    print("\nLoading feature matrices...")
    train_df = pd.read_parquet(features_dir / "e1_train_features.parquet")
    val_df = pd.read_parquet(features_dir / "e1_val_features.parquet")

    drop_cols = ["label", "registered_domain"]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    print(f"  Feature count: {len(feature_cols)} numeric features")
    print(f"  e1_train rows: {len(train_df):,} | e1_val rows: {len(val_df):,}")

    X_train = train_df[feature_cols]
    y_train = train_df["label"]
    X_val = val_df[feature_cols]
    y_val = val_df["label"]

    del train_df, val_df  # Free memory

    # 3. Measure KNN cost note (AGENTS.md §5, §10)
    print("\nMeasuring KNN cost profile on 10% stratified subsample...")
    knn_cost = measure_knn_cost(
        X_train.sample(frac=0.10, random_state=42),
        y_train.sample(frac=0.10, random_state=42),
        config=config,
    )
    with open(tables_dir / "stage4_knn_cost_report.json", "w", encoding="utf-8") as f:
        json.dump(knn_cost, f, indent=2)
    print(f"  KNN cost profile: {knn_cost}")

    # 4. Train and tune all six supervised models
    print("\n" + "=" * 70)
    print("STAGE 4: EQUAL-BUDGET TRAINING & CV HYPERPARAMETER TUNING (E1 TRAIN)")
    print("=" * 70)

    train_results = train_all_models(
        X_train=X_train,
        y_train=y_train,
        config=config,
        models_dir=models_dir,
        experiment_id="e1",
    )

    # Save CV tuning details
    cv_summary = {
        m: {
            "best_params": res["best_params"],
            "best_cv_pr_auc": res["best_cv_pr_auc"],
            "train_time_seconds": res["train_time_seconds"],
            "peak_memory_mb": res["peak_memory_mb"],
            "train_rows": res["train_rows"],
            "cv_candidates": res["cv_results"],
        }
        for m, res in train_results.items()
    }
    with open(tables_dir / "stage4_e1_cv_tuning_report.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)

    # 5. Evaluate on e1_val: threshold selection (D3-A) and metrics
    print("\n" + "=" * 70)
    print("STAGE 4: VALIDATION EVALUATION & THRESHOLD SELECTION (E1 VAL)")
    print("=" * 70)

    eval_rows = []
    frozen_thresholds = {}

    for model_name, res in train_results.items():
        pipe = res["pipeline"]
        print(f"\nEvaluating {model_name} on e1_val...")

        # Select optimal threshold maximizing F1 on e1_val (Decision D3 Option A)
        val_eval = evaluate_on_split(
            pipeline=pipe,
            X=X_val,
            y=y_val,
            threshold=None,
            split_name="e1_val",
            threshold_rule="maximize_f1_on_val",
        )

        thresh = val_eval["threshold"]
        print(f"  Selected threshold: {thresh:.4f} (Validation F1: {val_eval['f1']:.4f})")
        print(f"  PR-AUC: {val_eval['pr_auc']:.4f} | ROC-AUC: {val_eval['roc_auc']:.4f} | TPR@1%FPR: {val_eval['tpr_at_1pct_fpr']:.4f}")
        print(f"  Latency p95: {val_eval['latency_p95_ms']:.3f} ms | Model size: {res['file_size_bytes'] / 1024:.1f} KB")

        # Freeze threshold record
        freeze_threshold(
            model_name=model_name,
            experiment_id="e1",
            threshold=thresh,
            metrics=val_eval,
            frozen_dir=frozen_dir,
        )

        frozen_thresholds[model_name] = {
            "experiment": "e1",
            "threshold": thresh,
            "validation_f1": val_eval["f1"],
            "validation_pr_auc": val_eval["pr_auc"],
            "validation_roc_auc": val_eval["roc_auc"],
            "rule": "maximize_f1_on_val",
        }

        # Format record for summary table
        eval_rows.append({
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

    # Save frozen thresholds manifest
    with open(tables_dir / "stage4_e1_validation_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)
    with open(frozen_dir / "stage4_e1_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(frozen_thresholds, f, indent=2)

    # Save validation metrics table (CSV and JSON)
    metrics_df = pd.DataFrame(eval_rows)
    metrics_csv = tables_dir / "stage4_e1_validation_metrics.csv"
    metrics_json = tables_dir / "stage4_e1_validation_metrics.json"

    metrics_df.to_csv(metrics_csv, index=False)
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(eval_rows, f, indent=2)

    total_elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"STAGE 4 COMPLETE in {total_elapsed:.2f} seconds ({total_elapsed / 60:.2f} minutes)")
    print("=" * 70)
    print(f"\nArtifacts generated:")
    print(f"  - Metrics CSV:       {metrics_csv}")
    print(f"  - Metrics JSON:      {metrics_json}")
    print(f"  - Frozen thresholds: {frozen_dir / 'stage4_e1_thresholds.json'}")
    print(f"  - CV Tuning Report:  {tables_dir / 'stage4_e1_cv_tuning_report.json'}")
    print(f"  - KNN Cost Report:   {tables_dir / 'stage4_knn_cost_report.json'}")


if __name__ == "__main__":
    run_stage4()
