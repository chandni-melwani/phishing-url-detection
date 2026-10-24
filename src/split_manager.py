"""
split_manager.py
================
Creates and saves train/validation/test splits for E1, E2, E3 (Stage 2).

Split strategies:
- E1: Domain-grouped split stratified by label. Rows sharing the same
      registered domain are kept entirely in one partition.
- E2: Chronological split at month boundaries approved by the user (D2).
      Near-duplicates are removed across periods. Domains may appear in
      multiple periods (not removed).
- E3a: Train = PhreshPhish E2 train; Val = PhreshPhish E2 val;
       Test = all of PhiUSIIL after overlap removal.
- E3b: Train/Val from PhiUSIIL domain-grouped split;
       Test = PhreshPhish E2 test period.

Overlap removal:
- Primary variant: exact and normalized-URL duplicates removed.
- Sensitivity variant: also removes registered-domain overlap.

All splits are saved as Parquet files in data/processed/.
Test-set files are named with a 'held_out_' prefix as a reminder not
to read them before model and threshold are frozen in results/frozen/.

Boundaries and fractions must be read from config/protocol.yaml.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def make_e1_splits(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    random_seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create domain-grouped, label-stratified E1 train/val/test splits.

    Parameters
    ----------
    df:
        Cleaned PhreshPhish dataframe with 'registered_domain' and 'label'.
    train_frac, val_frac, test_frac:
        Approximate target fractions (must sum to 1.0).
    random_seed:
        Fixed random seed for reproducibility.
    output_dir:
        Directory to save Parquet files.

    Returns
    -------
    tuple of (train, val, test) DataFrames.
    """
    raise NotImplementedError("Implement in Stage 2")


def make_e2_splits(
    df: pd.DataFrame,
    train_end_month: str,
    val_end_month: str,
    date_col: str,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological E2 train/val/test splits at month boundaries.

    Parameters
    ----------
    df:
        Cleaned PhreshPhish dataframe with a parsed date column.
    train_end_month:
        Last month (inclusive) in the training period. Format: 'YYYY-MM'.
    val_end_month:
        Last month (inclusive) in the validation period. Format: 'YYYY-MM'.
    date_col:
        Name of the date column.
    output_dir:
        Directory to save Parquet files.

    Returns
    -------
    tuple of (train, val, test) DataFrames.
    """
    raise NotImplementedError("Implement in Stage 2")


def make_e3_splits(
    df_a_train: pd.DataFrame,
    df_a_val: pd.DataFrame,
    df_a_test: pd.DataFrame,
    df_b: pd.DataFrame,
    random_seed: int,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Create E3a and E3b splits with overlap removal.

    Returns both the primary variant (exact + normalized-URL overlap removed)
    and the sensitivity variant (also removes registered-domain overlap).

    Parameters
    ----------
    df_a_train, df_a_val, df_a_test:
        PhreshPhish E2 splits.
    df_b:
        Cleaned PhiUSIIL dataframe.
    random_seed:
        Fixed random seed for reproducibility.
    output_dir:
        Directory to save Parquet files.

    Returns
    -------
    dict
        Keys: 'e3a_train', 'e3a_val', 'e3a_test_primary',
              'e3a_test_sensitivity', 'e3b_train', 'e3b_val',
              'e3b_test_primary', 'e3b_test_sensitivity'.
    """
    raise NotImplementedError("Implement in Stage 2")


if __name__ == "__main__":
    pass
