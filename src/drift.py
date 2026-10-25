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
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> float:
    """Compute the Population Stability Index between two distributions.

    Parameters
    ----------
    expected:
        Feature values from the reference (e.g. training) set.
    actual:
        Feature values from the comparison (e.g. test) set.
    n_bins:
        Target number of quantile bins for numeric features.

    Returns
    -------
    float
        PSI value. Interpretation:
        < 0.10  → no significant shift
        0.10–0.25 → moderate shift
        >= 0.25 → significant / severe shift
    """
    exp_arr = np.asarray(expected)
    act_arr = np.asarray(actual)

    # Filter out NaNs if any
    exp_arr = exp_arr[~pd.isna(exp_arr)]
    act_arr = act_arr[~pd.isna(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    # Categorical / string handling
    if exp_arr.dtype == object or act_arr.dtype == object:
        categories = np.unique(np.concatenate([exp_arr, act_arr]))
        exp_counts = pd.Series(exp_arr).value_counts()
        act_counts = pd.Series(act_arr).value_counts()

        exp_pct = np.array([exp_counts.get(c, 0) / len(exp_arr) for c in categories])
        act_pct = np.array([act_counts.get(c, 0) / len(act_arr) for c in categories])
    else:
        # Numeric values: quantile-based binning
        quantiles = np.linspace(0, 100, n_bins + 1)
        bins = np.percentile(exp_arr, quantiles)
        bins = np.unique(bins)

        if len(bins) < 2:
            # All values in expected are identical
            min_val = min(float(np.min(exp_arr)), float(np.min(act_arr)))
            max_val = max(float(np.max(exp_arr)), float(np.max(act_arr)))
            if min_val == max_val:
                return 0.0
            bins = np.array([min_val - 1e-5, (min_val + max_val) / 2.0, max_val + 1e-5])
        else:
            bins[0] = min(float(bins[0]), float(np.min(act_arr))) - 1e-5
            bins[-1] = max(float(bins[-1]), float(np.max(act_arr))) + 1e-5

        exp_counts, _ = np.histogram(exp_arr, bins=bins)
        act_counts, _ = np.histogram(act_arr, bins=bins)

        exp_pct = exp_counts / len(exp_arr)
        act_pct = act_counts / len(act_arr)

    # Smooth zero probabilities with small epsilon
    eps = 1e-4
    exp_pct = np.where(exp_pct == 0, eps, exp_pct)
    act_pct = np.where(act_pct == 0, eps, act_pct)

    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi_value = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi_value), 6)


def ks_statistic(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Compute the two-sample Kolmogorov-Smirnov statistic and p-value.

    Parameters
    ----------
    expected:
        Feature values from the reference set.
    actual:
        Feature values from the comparison set.

    Returns
    -------
    tuple of (ks_stat, p_value).
    """
    exp_arr = np.asarray(expected)
    act_arr = np.asarray(actual)

    exp_arr = exp_arr[~pd.isna(exp_arr)]
    act_arr = act_arr[~pd.isna(act_arr)]

    if exp_arr.dtype == object or act_arr.dtype == object:
        # For categorical columns, rank categories by frequency in expected
        cats, inv_exp = np.unique(exp_arr, return_inverse=True)
        cat_map = {c: i for i, c in enumerate(cats)}
        inv_act = np.array([cat_map.get(x, len(cats)) for x in act_arr])
        res = stats.ks_2samp(inv_exp, inv_act)
    else:
        res = stats.ks_2samp(exp_arr, act_arr)

    return float(round(res.statistic, 6)), float(round(res.pvalue, 6))


def classify_drift(psi_val: float) -> str:
    """Classify drift severity according to standard industry benchmarks."""
    if psi_val < 0.10:
        return "none"
    elif psi_val < 0.25:
        return "moderate"
    else:
        return "severe"


def drift_report(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    split_name: str,
    output_dir: Path | str | None = None,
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
        Used in output filenames (e.g. 'e2_temporal', 'e3a_cross_source').
    output_dir:
        Optional directory to write the drift report CSV.

    Returns
    -------
    pd.DataFrame
        One row per feature: feature_name, psi, drift_level, ks_stat, ks_pvalue.
    """
    rows = []
    for f in feature_names:
        if f not in X_train.columns or f not in X_test.columns:
            continue
        exp_col = X_train[f]
        act_col = X_test[f]

        psi_val = psi(exp_col, act_col)
        ks_stat, ks_pval = ks_statistic(exp_col, act_col)
        level = classify_drift(psi_val)

        rows.append({
            "split_name": split_name,
            "feature": f,
            "psi": psi_val,
            "drift_level": level,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pval,
        })

    df = pd.DataFrame(rows)
    df.sort_values(by="psi", ascending=False, inplace=True)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        csv_file = out_path / f"drift_{split_name}.csv"
        df.to_csv(csv_file, index=False)

    return df
