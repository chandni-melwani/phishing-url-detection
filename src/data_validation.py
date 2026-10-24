"""
data_validation.py
==================
Data audit and quality reporting for Stage 1.

Produces:
- Dataset inventory (versions, license, fields, size)
- Data quality report (missing values, duplicate counts, label distribution)
- Temporal report for PhreshPhish (min/max date, monthly counts, class balance)
- Leakage report (exact and registered-domain overlap within A and between A and B)
- Scheme/www artifact report (per source, per class)
- Shortcut check (single-feature separability)

All outputs are written to results/tables/ as CSV/JSON.
No modelling is performed in this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def audit_dataset(
    df: pd.DataFrame,
    source_name: str,
    output_dir: Path,
) -> dict:
    """Compute and report basic dataset inventory and quality statistics.

    Parameters
    ----------
    df:
        Raw dataframe for one source.
    source_name:
        Human-readable label ('phreshphish' or 'phiusiil').
    output_dir:
        Directory to write the audit report files.

    Returns
    -------
    dict
        Summary statistics (row count, column names, missing counts,
        label distribution, duplicate counts).
    """
    raise NotImplementedError("Implement in Stage 1")


def temporal_report(
    df: pd.DataFrame,
    date_col: str,
    label_col: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Produce a monthly count and class-balance table for a dated dataset.

    Parameters
    ----------
    df:
        DataFrame with a parsed date column.
    date_col:
        Name of the date column.
    label_col:
        Name of the binary label column (1 = phishing).
    output_dir:
        Directory to write the temporal report CSV.

    Returns
    -------
    pd.DataFrame
        Monthly summary (year-month, total rows, phishing count, phishing rate).
    """
    raise NotImplementedError("Implement in Stage 1")


def leakage_report(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    url_col_a: str,
    url_col_b: str,
    output_dir: Path,
) -> dict:
    """Check for exact-URL and registered-domain overlap between two datasets.

    Parameters
    ----------
    df_a, df_b:
        DataFrames for the two sources.
    url_col_a, url_col_b:
        Names of the URL columns in each dataframe.
    output_dir:
        Directory to write overlap reports.

    Returns
    -------
    dict
        Counts of exact-URL overlaps and registered-domain overlaps,
        per class combination.
    """
    raise NotImplementedError("Implement in Stage 1")


def scheme_www_report(
    df: pd.DataFrame,
    url_col: str,
    label_col: str,
    source_name: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Measure the share of URLs with a scheme, https, and www per class.

    Parameters
    ----------
    df:
        DataFrame for one source.
    url_col:
        Name of the URL column.
    label_col:
        Name of the binary label column (1 = phishing).
    source_name:
        Human-readable label for the source.
    output_dir:
        Directory to write the report CSV.

    Returns
    -------
    pd.DataFrame
        Per-class counts and shares for scheme present, https, www prefix.
    """
    raise NotImplementedError("Implement in Stage 1")


def shortcut_check(
    df: pd.DataFrame,
    url_col: str,
    label_col: str,
    source_name: str,
    output_dir: Path,
) -> dict:
    """Check whether a trivial rule or single feature separates classes easily.

    Parameters
    ----------
    df:
        DataFrame for one source.
    url_col:
        Name of the URL column.
    label_col:
        Name of the binary label column (1 = phishing).
    source_name:
        Human-readable label for the source.
    output_dir:
        Directory to write the shortcut check report.

    Returns
    -------
    dict
        AUC-ROC for trivial baselines (URL length, label-majority, random).
    """
    raise NotImplementedError("Implement in Stage 1")


if __name__ == "__main__":
    pass
