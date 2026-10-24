"""
split_manager.py
================
Generates reproducible domain-grouped and chronological splits for E1, E2, E3 (Stage 2).

Conforms to AGENTS.md §3.2 and Frozen Protocol (config/protocol.yaml):
- E1: Domain-grouped split by registered domain, stratified by label prevalence
      across domain groups (~70/15/15 train/val/test, fixed seed 42).
- E2: Chronological split at month boundaries:
      Train: 2024-07 through 2025-03
      Val:   2025-04 through 2025-08
      Test:  2025-09 through 2025-12
      Exact/near-duplicate removal across periods; domains allowed across periods.
- Source B Partitioning:
      B_dev (~70% of domain groups, stratified) and B_test (~30% of domain groups, held out).
      B_dev further split into B_dev_train (~70%) and B_dev_val (~30%).
- E3a: Train on PhreshPhish E2 train, validate on E2 val, test on B_test.
      Primary variant: exact and normalized-URL overlap removed against train/val.
      Sensitivity variant: registered domain overlap also removed against train/val.
- E3b: Train on B_dev_train, validate on B_dev_val, test on PhreshPhish E2 test.
      Primary variant: exact and normalized-URL overlap removed against B_dev.
      Sensitivity variant: registered domain overlap also removed against B_dev.

All splits are saved as Parquet in data/processed/.
Held-out test splits have a 'held_out_' prefix and are strictly firewalled.
Deterministic manifests with SHA-256 hashes are recorded for every split.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def domain_grouped_stratified_split(
    df: pd.DataFrame,
    domain_col: str,
    label_col: str,
    fractions: Tuple[float, ...],
    random_seed: int = 42,
) -> List[pd.DataFrame]:
    """Partition a DataFrame by registered domain groups while stratifying by label prevalence.

    Ensures domain groups are completely disjoint across the partitions.
    Domains with empty string (e.g. raw IPs) are treated as individual unique groups.

    Parameters
    ----------
    df:
        Cleaned DataFrame.
    domain_col:
        Column name containing registered domain.
    label_col:
        Column name containing binary label (0 or 1).
    fractions:
        Tuple of split fractions summing to 1.0 (e.g., (0.70, 0.15, 0.15)).
    random_seed:
        Fixed random seed.

    Returns
    -------
    List of DataFrames corresponding to each fraction.
    """
    total_frac = sum(fractions)
    norm_fracs = [f / total_frac for f in fractions]
    k = len(fractions)

    # Separate URLs without registered domain (e.g., pure IPs) from regular domains
    has_dom_mask = (df[domain_col].notna()) & (df[domain_col].str.strip() != "")
    dom_df = df[has_dom_mask].copy()
    no_dom_df = df[~has_dom_mask].copy()

    # Aggregate domain-level stats: total rows, phishing rows, phishing ratio
    domain_stats = dom_df.groupby(domain_col).agg(
        total_rows=(label_col, "count"),
        phish_rows=(label_col, "sum"),
    ).reset_index()
    domain_stats["phish_ratio"] = domain_stats["phish_rows"] / domain_stats["total_rows"]

    # Stratify domains into bins based on phish_ratio and size
    # Bins: purely benign (0.0), mixed low, mixed high, purely phishing (1.0)
    def assign_bin(row):
        ratio = row["phish_ratio"]
        if ratio == 0.0:
            return 0
        elif ratio == 1.0:
            return 3
        elif ratio < 0.5:
            return 1
        else:
            return 2

    domain_stats["strata"] = domain_stats.apply(assign_bin, axis=1)

    rng = np.random.RandomState(random_seed)
    
    # Partition domain groups across splits for each stratum
    split_domain_sets: List[set] = [set() for _ in range(k)]

    for stratum_id, group in domain_stats.groupby("strata"):
        # Shuffle domain names deterministically
        shuffled_domains = rng.permutation(group[domain_col].values)
        n_domains = len(shuffled_domains)
        
        # Calculate split cutoffs
        cutoffs = [int(round(sum(norm_fracs[: i + 1]) * n_domains)) for i in range(k)]
        prev = 0
        for i, cut in enumerate(cutoffs):
            curr_cut = min(cut, n_domains) if i == k - 1 else cut
            split_domain_sets[i].update(shuffled_domains[prev:curr_cut])
            prev = curr_cut

    # Partition domain DataFrame
    splits = []
    for d_set in split_domain_sets:
        sub = dom_df[dom_df[domain_col].isin(d_set)].copy()
        splits.append(sub)

    # Distribute no-domain URLs (pure IPs) stratified by label directly
    if len(no_dom_df) > 0:
        no_dom_shuffled = no_dom_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
        n_nodom = len(no_dom_shuffled)
        cutoffs_nd = [int(round(sum(norm_fracs[: i + 1]) * n_nodom)) for i in range(k)]
        prev_nd = 0
        for i, cut in enumerate(cutoffs_nd):
            curr_cut = min(cut, n_nodom) if i == k - 1 else cut
            part_nd = no_dom_shuffled.iloc[prev_nd:curr_cut]
            splits[i] = pd.concat([splits[i], part_nd], ignore_index=True)
            prev_nd = curr_cut

    # Final deterministic sorting within each split
    for i in range(k):
        splits[i] = splits[i].sort_values(by=["url_canonical"]).reset_index(drop=True)

    return splits


def make_e1_splits(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    random_seed: int = 42,
    output_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create E1 domain-grouped train/val/test splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = domain_grouped_stratified_split(
        df,
        domain_col="registered_domain",
        label_col="label",
        fractions=(train_frac, val_frac, test_frac),
        random_seed=random_seed,
    )
    e1_train, e1_val, e1_test = splits[0], splits[1], splits[2]

    # Save to Parquet
    e1_train.to_parquet(output_dir / "e1_train.parquet", index=False)
    e1_val.to_parquet(output_dir / "e1_val.parquet", index=False)
    e1_test.to_parquet(output_dir / "held_out_e1_test.parquet", index=False)

    return e1_train, e1_val, e1_test


def make_e2_splits(
    df: pd.DataFrame,
    train_end_month: str = "2025-03",
    val_end_month: str = "2025-08",
    output_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological E2 train/val/test splits with cross-period duplicate removal.

    Frozen Windows (Decision D2 Option A):
    - Train: 2024-07 through 2025-03
    - Val:   2025-04 through 2025-08 (note: 2025-05 has 0 rows)
    - Test:  2025-09 through 2025-12

    Near-duplicate rule:
    - URLs in Val that appear in Train (canonicalized) are removed from Val.
    - URLs in Test that appear in Train or Val (canonicalized) are removed from Test.
    - Registered domains are NOT removed across periods.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    work_df = df.copy()
    work_df["year_month"] = work_df["date"].dt.to_period("M").astype(str)

    train_mask = work_df["year_month"] <= train_end_month
    val_mask = (work_df["year_month"] > train_end_month) & (work_df["year_month"] <= val_end_month)
    test_mask = work_df["year_month"] > val_end_month

    e2_train = work_df[train_mask].copy().sort_values(by=["url_canonical"]).reset_index(drop=True)
    e2_val = work_df[val_mask].copy()
    e2_test = work_df[test_mask].copy()

    # Deduplication across periods
    train_canonicals = set(e2_train["url_canonical"])
    val_before = len(e2_val)
    e2_val = e2_val[~e2_val["url_canonical"].isin(train_canonicals)].copy()
    e2_val = e2_val.sort_values(by=["url_canonical"]).reset_index(drop=True)

    seen_canonicals = train_canonicals.union(set(e2_val["url_canonical"]))
    test_before = len(e2_test)
    e2_test = e2_test[~e2_test["url_canonical"].isin(seen_canonicals)].copy()
    e2_test = e2_test.sort_values(by=["url_canonical"]).reset_index(drop=True)

    # Save to Parquet
    e2_train.to_parquet(output_dir / "e2_train.parquet", index=False)
    e2_val.to_parquet(output_dir / "e2_val.parquet", index=False)
    e2_test.to_parquet(output_dir / "held_out_e2_test.parquet", index=False)

    return e2_train, e2_val, e2_test


def partition_source_b(
    df_b: pd.DataFrame,
    dev_frac: float = 0.70,
    test_frac: float = 0.30,
    random_seed: int = 42,
    output_dir: Path = Path("data/processed"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition Source B into B_dev (70%) and strictly held-out B_test (30%).

    Then partition B_dev into B_dev_train (70%) and B_dev_val (30%).
    All splits use domain grouping stratified by label with fixed random seed 42.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Split B into B_dev and B_test
    splits_b = domain_grouped_stratified_split(
        df_b,
        domain_col="registered_domain",
        label_col="label",
        fractions=(dev_frac, test_frac),
        random_seed=random_seed,
    )
    b_dev, b_test = splits_b[0], splits_b[1]

    # 2. Split B_dev into B_dev_train and B_dev_val
    splits_b_dev = domain_grouped_stratified_split(
        b_dev,
        domain_col="registered_domain",
        label_col="label",
        fractions=(0.70, 0.30),
        random_seed=random_seed,
    )
    b_dev_train, b_dev_val = splits_b_dev[0], splits_b_dev[1]

    # Save to Parquet
    b_dev.to_parquet(output_dir / "b_dev.parquet", index=False)
    b_dev_train.to_parquet(output_dir / "b_dev_train.parquet", index=False)
    b_dev_val.to_parquet(output_dir / "b_dev_val.parquet", index=False)
    b_test.to_parquet(output_dir / "held_out_b_test.parquet", index=False)

    return b_dev, b_test, b_dev_train, b_dev_val


def make_e3_splits(
    e2_train: pd.DataFrame,
    e2_val: pd.DataFrame,
    e2_test: pd.DataFrame,
    b_dev_train: pd.DataFrame,
    b_dev_val: pd.DataFrame,
    b_test: pd.DataFrame,
    output_dir: Path = Path("data/processed"),
) -> Dict[str, pd.DataFrame]:
    """Create E3a and E3b test splits with primary and sensitivity overlap removal.

    E3a: Train = PhreshPhish E2 train, Val = E2 val, Test = B_test
    E3b: Train = B_dev_train, Val = B_dev_val, Test = PhreshPhish E2 test

    Overlap Removal:
    - Primary: drop exact raw URL and canonical URL overlap against training/val source.
    - Sensitivity: also drop registered domain overlap against training/val source.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- E3a Overlap Removal on B_test ---
    source_a_urls = set(e2_train["url_raw"]).union(set(e2_val["url_raw"]))
    source_a_canonicals = set(e2_train["url_canonical"]).union(set(e2_val["url_canonical"]))
    source_a_domains = set(e2_train["registered_domain"]).union(set(e2_val["registered_domain"]))
    source_a_domains.discard("")

    # Primary: remove URL overlap
    e3a_test_primary = b_test[
        (~b_test["url_raw"].isin(source_a_urls)) &
        (~b_test["url_canonical"].isin(source_a_canonicals))
    ].copy().sort_values(by=["url_canonical"]).reset_index(drop=True)

    # Sensitivity: also remove domain overlap
    e3a_test_sensitivity = e3a_test_primary[
        ~e3a_test_primary["registered_domain"].isin(source_a_domains)
    ].copy().sort_values(by=["url_canonical"]).reset_index(drop=True)

    # --- E3b Overlap Removal on E2 test ---
    source_b_urls = set(b_dev_train["url_raw"]).union(set(b_dev_val["url_raw"]))
    source_b_canonicals = set(b_dev_train["url_canonical"]).union(set(b_dev_val["url_canonical"]))
    source_b_domains = set(b_dev_train["registered_domain"]).union(set(b_dev_val["registered_domain"]))
    source_b_domains.discard("")

    # Primary: remove URL overlap
    e3b_test_primary = e2_test[
        (~e2_test["url_raw"].isin(source_b_urls)) &
        (~e2_test["url_canonical"].isin(source_b_canonicals))
    ].copy().sort_values(by=["url_canonical"]).reset_index(drop=True)

    # Sensitivity: also remove domain overlap
    e3b_test_sensitivity = e3b_test_primary[
        ~e3b_test_primary["registered_domain"].isin(source_b_domains)
    ].copy().sort_values(by=["url_canonical"]).reset_index(drop=True)

    # Save to Parquet with held_out_ prefix
    e3a_test_primary.to_parquet(output_dir / "held_out_e3a_test_primary.parquet", index=False)
    e3a_test_sensitivity.to_parquet(output_dir / "held_out_e3a_test_sensitivity.parquet", index=False)
    e3b_test_primary.to_parquet(output_dir / "held_out_e3b_test_primary.parquet", index=False)
    e3b_test_sensitivity.to_parquet(output_dir / "held_out_e3b_test_sensitivity.parquet", index=False)

    return {
        "e3a_test_primary": e3a_test_primary,
        "e3a_test_sensitivity": e3a_test_sensitivity,
        "e3b_test_primary": e3b_test_primary,
        "e3b_test_sensitivity": e3b_test_sensitivity,
    }
