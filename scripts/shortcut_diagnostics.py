"""
shortcut_diagnostics.py
=======================
Compute per-feature univariate ROC-AUC on development training splits (Stage 3).

AGENTS.md §6 requires a shortcut check on A_diag_subset (Stage 1) and B_dev (Stage 2).
This Stage 3 script runs the check on the precomputed feature matrices for
e1_train and b_dev_train only — development data, strictly no held-out paths.

Protocol:
- For each of the 27 numeric features (all except tld_category which is categorical),
  compute the one-vs-rest univariate ROC-AUC (phishing=1) from sklearn.
- For tld_category (string), label-encode and compute ROC-AUC as a categorical shortcut check.
- Output is saved to results/tables/stage3_shortcut_diagnostics.json.
- This script MUST NOT open any path containing 'held_out'.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Firewall guard
# ---------------------------------------------------------------------------

HELD_OUT_PATTERN = re.compile(r"held.?out", re.IGNORECASE)


def _guard(path: str | Path) -> Path:
    """Raise if path refers to a held-out partition."""
    p = Path(path)
    if HELD_OUT_PATTERN.search(str(p)):
        raise ValueError(
            f"FIREWALL VIOLATION: shortcut_diagnostics attempted to read held-out path: {p!r}"
        )
    return p


# ---------------------------------------------------------------------------
# Splits to analyse (development only)
# ---------------------------------------------------------------------------

DEV_TRAIN_SPLITS = [
    ("e1_train", "data/processed/features/e1_train_features.parquet"),
    ("b_dev_train", "data/processed/features/b_dev_train_features.parquet"),
]


def _compute_univariate_aucs(df: pd.DataFrame) -> dict[str, float]:
    """Return {feature_name: roc_auc} for every feature column."""
    y = df["label"].values
    aucs: dict[str, float] = {}

    feature_cols = [c for c in df.columns if c not in ("label", "registered_domain")]

    for col in feature_cols:
        raw = df[col]

        if raw.dtype == object or str(raw.dtype) == "category":
            # Categorical: label-encode and use ordinal score
            enc = LabelEncoder()
            scores = enc.fit_transform(raw.fillna("__missing__")).astype(float)
        else:
            scores = raw.fillna(0.0).astype(float).values

        try:
            auc = roc_auc_score(y, scores)
            # Mirror: if AUC < 0.5 a higher score predicts benign; report max(auc, 1-auc)
            auc = max(auc, 1.0 - auc)
        except Exception:
            auc = float("nan")

        aucs[col] = round(float(auc), 4)

    return aucs


def run_shortcut_diagnostics() -> None:
    print("=" * 70)
    print("STAGE 3: SHORTCUT DIAGNOSTICS (DEVELOPMENT SPLITS)")
    print("=" * 70)

    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {}
    t0 = time.time()

    for split_name, feat_path in DEV_TRAIN_SPLITS:
        p = _guard(feat_path)
        if not p.exists():
            print(f"  WARNING: {feat_path} not found — skipping {split_name}.")
            continue

        print(f"\nLoading {split_name} features from {feat_path} ...")
        df = pd.read_parquet(p)
        n_rows = len(df)
        n_phishing = int((df["label"] == 1).sum())
        prevalence = round(n_phishing / n_rows, 4) if n_rows > 0 else 0.0
        print(f"  Rows: {n_rows:,} | Phishing: {n_phishing:,} | Prevalence: {prevalence:.4f}")

        t_split = time.time()
        aucs = _compute_univariate_aucs(df)
        elapsed = round(time.time() - t_split, 2)

        # Sort by descending AUC for readability
        sorted_aucs = dict(sorted(aucs.items(), key=lambda kv: kv[1], reverse=True))

        top5 = list(sorted_aucs.items())[:5]
        print(f"  Top-5 univariate ROC-AUC ({elapsed}s):")
        for feat, auc in top5:
            print(f"    {feat:<30s}  AUC={auc:.4f}")

        max_auc = max(aucs.values())
        trivial_flag = max_auc > 0.99

        if trivial_flag:
            print(
                f"  WARNING: max single-feature AUC={max_auc:.4f} suggests a potential "
                f"shortcut feature. Reporting as flagged — stopping for user review."
            )

        results[split_name] = {
            "rows": n_rows,
            "n_phishing": n_phishing,
            "prevalence": prevalence,
            "elapsed_seconds": elapsed,
            "trivial_shortcut_flagged": trivial_flag,
            "max_univariate_auc": round(max_auc, 4),
            "per_feature_roc_auc": sorted_aucs,
        }

    total_elapsed = round(time.time() - t0, 2)
    out_path = tables_dir / "stage3_shortcut_diagnostics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nShortcut diagnostics complete in {total_elapsed:.2f}s.")
    print(f"Results saved to {out_path}")

    # Final flag summary
    flagged = [s for s, r in results.items() if r.get("trivial_shortcut_flagged")]
    if flagged:
        print(f"\nFLAGGED splits (max AUC > 0.99): {flagged}")
        print("Review before proceeding to Stage 4.")
    else:
        print("\nNo trivial shortcuts detected (max single-feature AUC <= 0.99 on all splits).")


if __name__ == "__main__":
    run_shortcut_diagnostics()
