"""
precompute_features.py
======================
Precomputes deterministic feature matrices for all DEVELOPMENT partitions (Stage 3).

Strictly follows AGENTS.md §3.2 and §3.3:
- Precomputes features ONLY for development splits:
  - e1_train, e1_val
  - e2_train, e2_val
  - b_dev_train, b_dev_val
- Test-Set Firewall:
  - Held-out test sets (held_out_e1_test, held_out_e2_test, held_out_b_test,
    held_out_e3a_test_*, held_out_e3b_test_*) are strictly firewalled.
  - No features are computed or saved for held-out test sets until Stage 5.
- Computes feature matrices, verifies 0 missing values, and saves to:
  data/processed/features/{split_name}_features.parquet
- Saves feature manifest with row counts, columns, and SHA-256 hashes to:
  results/tables/stage3_features_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from src.feature_extraction import extract_features_batch, load_feature_config


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


DEV_SPLITS = [
    ("e1_train", "data/processed/e1_train.parquet"),
    ("e1_val", "data/processed/e1_val.parquet"),
    ("e2_train", "data/processed/e2_train.parquet"),
    ("e2_val", "data/processed/e2_val.parquet"),
    ("b_dev_train", "data/processed/b_dev_train.parquet"),
    ("b_dev_val", "data/processed/b_dev_val.parquet"),
]


def run_precomputation(batch_size: int = 50000):
    print("=" * 70)
    print("STAGE 3: PRECOMPUTING DEVELOPMENT FEATURE MATRICES")
    print("=" * 70)
    t0 = time.time()

    features_dir = Path("data/processed/features")
    features_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    config = load_feature_config()
    manifest = {}

    for split_name, split_path in DEV_SPLITS:
        p = Path(split_path)
        if not p.exists():
            raise FileNotFoundError(f"Missing required development split: {split_path}")

        print(f"\nProcessing {split_name} from {split_path}...")
        t_split = time.time()
        df = pd.read_parquet(p)
        n_rows = len(df)
        print(f"  Rows: {n_rows:,}")

        # Extract features in batches to ensure low memory footprint
        chunks = []
        for start_idx in range(0, n_rows, batch_size):
            end_idx = min(start_idx + batch_size, n_rows)
            url_chunk = df["url_canonical"].iloc[start_idx:end_idx]
            feat_chunk = extract_features_batch(url_chunk, config=config)
            chunks.append(feat_chunk)

        features_df = pd.concat(chunks, ignore_index=True)

        # Include label and metadata columns
        features_df["label"] = df["label"].values
        features_df["registered_domain"] = df["registered_domain"].values

        # Quality check: assert 0 null values in feature columns
        null_count = int(features_df.isna().sum().sum())
        assert null_count == 0, f"Null values detected in {split_name} features: {null_count}"

        out_path = features_dir / f"{split_name}_features.parquet"
        features_df.to_parquet(out_path, index=False)
        elapsed_split = time.time() - t_split
        f_size = out_path.stat().st_size
        f_sha = sha256_file(out_path)

        manifest[split_name] = {
            "source_split": split_path,
            "feature_matrix_file": str(out_path.name),
            "rows": n_rows,
            "feature_count": 28,
            "total_columns": len(features_df.columns),
            "null_count": null_count,
            "file_size_bytes": f_size,
            "sha256": f_sha,
            "elapsed_seconds": round(elapsed_split, 2),
        }

        print(f"  Saved to {out_path} ({f_size:,} bytes, {elapsed_split:.2f}s, SHA-256: {f_sha[:16]}...)")

    manifest_path = tables_dir / "stage3_features_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    total_elapsed = time.time() - t0
    print(f"\nPrecomputation complete in {total_elapsed:.2f} seconds.")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    run_precomputation()
