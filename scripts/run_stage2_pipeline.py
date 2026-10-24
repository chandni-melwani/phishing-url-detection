"""
run_stage2_pipeline.py
======================
Executes Stage 2 Data Preparation and Splits.

Steps:
1. Loads raw datasets (data/raw/phreshphish_raw.parquet and data/raw/phiusiil_raw.parquet).
2. Cleans and canonicalizes datasets with Decision D1 Option A (src/preprocessing.py).
   - Drops exact duplicates.
   - Purges conflicting labels on canonicalized URLs.
   - Drops normalized-URL duplicates.
   - Saves data/processed/phreshphish_clean.parquet and data/processed/phiusiil_clean.parquet.
   - Records cleaning report in results/tables/data_cleaning_summary.json.
3. Generates reproducible splits (src/split_manager.py):
   - E1 (70/15/15 domain-grouped stratified).
   - E2 (chronological with cross-period deduplication).
   - Source B partition: B_dev (70%) and B_test (30%, held-out for E3a).
     B_dev further split into B_dev_train (70%) and B_dev_val (30%).
   - E3a & E3b test sets with primary and sensitivity overlap removal.
   - Saves split manifest with row counts, domain counts, class balances, and SHA-256 hashes
     to results/tables/stage2_split_manifest.json.
4. Audits B_dev partition (firewalling held_out_b_test):
   - Data quality, class prevalence, domain group quantiles.
   - Scheme and www prevalence by class (D1 empirical validation on Source B).
   - Shortcut check (URL length separability and majority baseline on B_dev).
   - Saves audit to results/tables/b_dev_audit_and_diagnostics.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_loader import load_phiusiil, load_phreshphish
from src.preprocessing import clean_dataframe
from src.split_manager import (
    make_e1_splits,
    make_e2_splits,
    make_e3_splits,
    partition_source_b,
    sha256_file,
)


def run_pipeline():
    print("=" * 70)
    print("STARTING STAGE 2: DATA PREPARATION, SPLITS, AND B_DEV AUDIT")
    print("=" * 70)
    t0 = time.time()

    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. LOAD RAW DATA
    # -------------------------------------------------------------
    print("\n--- 1. LOADING RAW DATASETS ---")
    df_a_raw = load_phreshphish()
    df_b_raw = load_phiusiil()
    print(f"Source A (PhreshPhish): {len(df_a_raw):,} rows")
    print(f"Source B (PhiUSIIL):    {len(df_b_raw):,} rows")

    # -------------------------------------------------------------
    # 2. CLEAN AND CANONICALIZE
    # -------------------------------------------------------------
    print("\n--- 2. CLEANING AND CANONICALIZING (DECISION D1 OPTION A) ---")
    print("Processing Source A...")
    df_a_clean, stats_a = clean_dataframe(
        df_a_raw,
        url_col="url",
        label_col="label",
        source_id="phreshphish",
        date_col="date",
    )
    path_a_clean = processed_dir / "phreshphish_clean.parquet"
    df_a_clean.to_parquet(path_a_clean, index=False)
    stats_a["output_path"] = str(path_a_clean)
    stats_a["file_size_bytes"] = path_a_clean.stat().st_size
    stats_a["sha256"] = sha256_file(path_a_clean)

    print("Processing Source B...")
    df_b_clean, stats_b = clean_dataframe(
        df_b_raw,
        url_col="URL",
        label_col="label",
        source_id="phiusiil",
        date_col=None,
    )
    path_b_clean = processed_dir / "phiusiil_clean.parquet"
    df_b_clean.to_parquet(path_b_clean, index=False)
    stats_b["output_path"] = str(path_b_clean)
    stats_b["file_size_bytes"] = path_b_clean.stat().st_size
    stats_b["sha256"] = sha256_file(path_b_clean)

    cleaning_summary = {"source_a": stats_a, "source_b": stats_b}
    with open(tables_dir / "data_cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_summary, f, indent=2)

    print(f"Source A Clean: {len(df_a_clean):,} rows ({stats_a['exact_duplicates_removed']} exact dups, {stats_a['label_conflict_rows_removed']} conflict rows, {stats_a['normalized_duplicates_removed']} norm dups removed)")
    print(f"Source B Clean: {len(df_b_clean):,} rows ({stats_b['exact_duplicates_removed']} exact dups, {stats_b['label_conflict_rows_removed']} conflict rows, {stats_b['normalized_duplicates_removed']} norm dups removed)")

    # -------------------------------------------------------------
    # 3. GENERATE SPLITS
    # -------------------------------------------------------------
    print("\n--- 3. GENERATING REPRODUCIBLE SPLITS ---")
    
    # 3.1 E1 Splits (Source A 70/15/15 domain-grouped)
    print("Generating E1 splits (PhreshPhish domain-grouped stratified)...")
    e1_train, e1_val, e1_test = make_e1_splits(
        df_a_clean,
        train_frac=0.70,
        val_frac=0.15,
        test_frac=0.15,
        random_seed=42,
        output_dir=processed_dir,
    )

    # 3.2 E2 Splits (Source A Chronological)
    print("Generating E2 splits (PhreshPhish chronological)...")
    e2_train, e2_val, e2_test = make_e2_splits(
        df_a_clean,
        train_end_month="2025-03",
        val_end_month="2025-08",
        output_dir=processed_dir,
    )

    # 3.3 Source B Partitioning (B_dev 70% / B_test 30%)
    print("Partitioning Source B (domain-grouped into B_dev and held-out B_test)...")
    b_dev, b_test, b_dev_train, b_dev_val = partition_source_b(
        df_b_clean,
        dev_frac=0.70,
        test_frac=0.30,
        random_seed=42,
        output_dir=processed_dir,
    )

    # 3.4 E3 Splits (Overlap removal)
    print("Generating E3a and E3b test splits with primary and sensitivity overlap removal...")
    e3_splits = make_e3_splits(
        e2_train=e2_train,
        e2_val=e2_val,
        e2_test=e2_test,
        b_dev_train=b_dev_train,
        b_dev_val=b_dev_val,
        b_test=b_test,
        output_dir=processed_dir,
    )

    # -------------------------------------------------------------
    # 4. MANIFEST COMPILATION & VERIFICATION
    # -------------------------------------------------------------
    print("\n--- 4. COMPILING SPLIT MANIFEST AND VERIFYING INTEGRITY ---")
    manifest_splits = {
        "e1_train": {"df": e1_train, "file": "e1_train.parquet", "role": "dev_train"},
        "e1_val": {"df": e1_val, "file": "e1_val.parquet", "role": "dev_val"},
        "e1_test": {"df": e1_test, "file": "held_out_e1_test.parquet", "role": "held_out_test"},
        "e2_train": {"df": e2_train, "file": "e2_train.parquet", "role": "dev_train"},
        "e2_val": {"df": e2_val, "file": "e2_val.parquet", "role": "dev_val"},
        "e2_test": {"df": e2_test, "file": "held_out_e2_test.parquet", "role": "held_out_test"},
        "b_dev": {"df": b_dev, "file": "b_dev.parquet", "role": "b_dev_partition"},
        "b_dev_train": {"df": b_dev_train, "file": "b_dev_train.parquet", "role": "dev_train"},
        "b_dev_val": {"df": b_dev_val, "file": "b_dev_val.parquet", "role": "dev_val"},
        "b_test": {"df": b_test, "file": "held_out_b_test.parquet", "role": "held_out_test"},
        "e3a_test_primary": {"df": e3_splits["e3a_test_primary"], "file": "held_out_e3a_test_primary.parquet", "role": "held_out_test"},
        "e3a_test_sensitivity": {"df": e3_splits["e3a_test_sensitivity"], "file": "held_out_e3a_test_sensitivity.parquet", "role": "held_out_test"},
        "e3b_test_primary": {"df": e3_splits["e3b_test_primary"], "file": "held_out_e3b_test_primary.parquet", "role": "held_out_test"},
        "e3b_test_sensitivity": {"df": e3_splits["e3b_test_sensitivity"], "file": "held_out_e3b_test_sensitivity.parquet", "role": "held_out_test"},
    }

    manifest_output = {}
    for name, item in manifest_splits.items():
        df_curr = item["df"]
        fpath = processed_dir / item["file"]
        phish_cnt = int((df_curr["label"] == 1).sum())
        benign_cnt = int((df_curr["label"] == 0).sum())
        total_cnt = len(df_curr)
        dom_cnt = int(df_curr["registered_domain"].nunique())

        manifest_output[name] = {
            "file": item["file"],
            "role": item["role"],
            "total_rows": total_cnt,
            "phishing_count": phish_cnt,
            "benign_count": benign_cnt,
            "phishing_prevalence": round(phish_cnt / total_cnt, 4) if total_cnt > 0 else 0,
            "unique_registered_domains": dom_cnt,
            "file_size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }

    with open(tables_dir / "stage2_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_output, f, indent=2)

    # Integrity verification
    # 1. E1 domain disjointness
    e1_tr_doms = set(e1_train["registered_domain"][e1_train["registered_domain"] != ""])
    e1_va_doms = set(e1_val["registered_domain"][e1_val["registered_domain"] != ""])
    e1_te_doms = set(e1_test["registered_domain"][e1_test["registered_domain"] != ""])
    assert len(e1_tr_doms.intersection(e1_va_doms)) == 0, "E1 Train/Val domain overlap detected!"
    assert len(e1_tr_doms.intersection(e1_te_doms)) == 0, "E1 Train/Test domain overlap detected!"
    assert len(e1_va_doms.intersection(e1_te_doms)) == 0, "E1 Val/Test domain overlap detected!"

    # 2. Source B domain disjointness (B_dev vs B_test)
    b_dev_doms = set(b_dev["registered_domain"][b_dev["registered_domain"] != ""])
    b_test_doms = set(b_test["registered_domain"][b_test["registered_domain"] != ""])
    assert len(b_dev_doms.intersection(b_test_doms)) == 0, "B_dev and B_test domain overlap detected!"

    # 3. B_dev sub-split domain disjointness
    b_tr_doms = set(b_dev_train["registered_domain"][b_dev_train["registered_domain"] != ""])
    b_va_doms = set(b_dev_val["registered_domain"][b_dev_val["registered_domain"] != ""])
    assert len(b_tr_doms.intersection(b_va_doms)) == 0, "B_dev_train and B_dev_val domain overlap detected!"

    print("Disjoint domain checks PASSED across all partitions.")

    # -------------------------------------------------------------
    # 5. SOURCE B DEVELOPMENT SET (B_DEV) AUDIT & DIAGNOSTICS
    # -------------------------------------------------------------
    print("\n--- 5. RUNNING SOURCE B DEVELOPMENT SET (B_DEV) DIAGNOSTICS ---")
    # Strictly evaluates B_dev only (held_out_b_test remains completely firewalled)
    b_dev_rows = len(b_dev)
    b_dev_phish = int((b_dev["label"] == 1).sum())
    b_dev_benign = int((b_dev["label"] == 0).sum())

    # Scheme and WWW diagnostics on B_dev
    b_dev_benign_sub = b_dev[b_dev["label"] == 0]
    b_dev_phish_sub = b_dev[b_dev["label"] == 1]

    scheme_b_dev = {
        "benign": {
            "total_urls": len(b_dev_benign_sub),
            "has_scheme_pct": round(float(b_dev_benign_sub["has_scheme"].mean() * 100), 2),
            "is_https_pct": round(float(b_dev_benign_sub["is_https"].mean() * 100), 2),
            "has_www_pct": round(float(b_dev_benign_sub["has_www"].mean() * 100), 2),
        },
        "phishing": {
            "total_urls": len(b_dev_phish_sub),
            "has_scheme_pct": round(float(b_dev_phish_sub["has_scheme"].mean() * 100), 2),
            "is_https_pct": round(float(b_dev_phish_sub["is_https"].mean() * 100), 2),
            "has_www_pct": round(float(b_dev_phish_sub["has_www"].mean() * 100), 2),
        },
    }

    # Shortcut check on B_dev (URL length ROC-AUC)
    y_b_dev = b_dev["label"].values
    len_b_dev = b_dev["url_raw"].str.len().values
    auc_b_dev_len = float(roc_auc_score(y_b_dev, len_b_dev))

    # Domain group quantiles on B_dev
    b_dom_counts = b_dev["registered_domain"][b_dev["registered_domain"] != ""].value_counts()
    b_dev_domain_quantiles = {
        "p50": float(b_dom_counts.quantile(0.50)),
        "p90": float(b_dom_counts.quantile(0.90)),
        "p95": float(b_dom_counts.quantile(0.95)),
        "p99": float(b_dom_counts.quantile(0.99)),
        "max": int(b_dom_counts.max()),
        "total_unique_domains": int(len(b_dom_counts)),
    }

    b_dev_audit = {
        "partition": "B_dev (Source B Development Partition)",
        "total_rows": b_dev_rows,
        "phishing_count": b_dev_phish,
        "benign_count": b_dev_benign,
        "phishing_prevalence": round(b_dev_phish / b_dev_rows, 4),
        "domain_group_quantiles": b_dev_domain_quantiles,
        "scheme_and_www_diagnostics": scheme_b_dev,
        "shortcut_check": {
            "url_length_roc_auc": round(auc_b_dev_len, 4),
            "trivial_separable": auc_b_dev_len > 0.85 or auc_b_dev_len < 0.15,
            "majority_baseline_roc_auc": 0.50,
        },
    }

    with open(tables_dir / "b_dev_audit_and_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(b_dev_audit, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nStage 2 Pipeline completed successfully in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    run_pipeline()
