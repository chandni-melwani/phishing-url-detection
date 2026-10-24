"""
drift.py
========
Feature drift analysis between train and test splits (Stage 6).

Computes per-feature:
- Population Stability Index (PSI): measures distributional shift.
- Kolmogorov-Smirnov (KS) statistic and p-value: two-sample test
  for distributional difference.

Results are written to results/tables/ and linked to degradation metrics
in the Stage 6 analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute the Population Stability Index between two distributions.

    Parameters
    ----------
    expected:
        Feature values from the training set.
    actual:
        Feature values from the test set.
    n_bins:
        Number of bins for discretization (applied to expected).

    Returns
    -------
    float
        PSI value. Interpretation:
        < 0.1  → no significant shift
        0.1–0.2 → moderate shift
        > 0.2  → significant shift
    """
    raise NotImplementedError("Implement in Stage 6")


def ks_statistic(
    expected: np.ndarray,
    actual: np.ndarray,
) -> tuple[float, float]:
    """Compute the two-sample KS statistic and p-value.

    Parameters
    ----------
    expected:
        Feature values from the training set.
    actual:
        Feature values from the test set.

    Returns
    -------
    tuple of (ks_stat, p_value).
    """
    raise NotImplementedError("Implement in Stage 6")


def drift_report(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    split_name: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Compute PSI and KS for all features between train and test splits.

    Parameters
    ----------
    X_train:
        Training feature matrix.
    X_test:
        Test feature matrix.
    feature_names:
        Ordered list of feature names.
    split_name:
        Used in output filenames (e.g. 'e2', 'e3a').
    output_dir:
        Directory to write the drift report CSV.

    Returns
    -------
    pd.DataFrame
        One row per feature: feature_name, psi, ks_stat, ks_pvalue.
    """
    raise NotImplementedError("Implement in Stage 6")


if __name__ == "__main__":
    pass
