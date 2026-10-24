"""
feature_stability.py
====================
Feature importance and stability analysis (Stage 6).

Produces:
- Permutation importance per experiment setting (E1, E2, E3a, E3b).
- Top-k feature overlap: Jaccard index between importance rankings
  across settings.
- Spearman rank correlation of importance rankings across settings.

All analysis uses saved model pipelines and cached Parquet feature matrices.
No re-training is performed in this module.
Results are written to results/tables/ and results/figures/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def permutation_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int,
    random_seed: int,
    split_name: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Compute permutation importance for one model on one split.

    Parameters
    ----------
    pipeline:
        Fitted Pipeline.
    X:
        Feature matrix (test or validation split).
    y:
        True labels.
    n_repeats:
        Number of permutation repeats.
    random_seed:
        Fixed seed for reproducibility.
    split_name:
        Used in output filenames.
    output_dir:
        Directory to write results.

    Returns
    -------
    pd.DataFrame
        Feature names with mean and std importance scores.
    """
    raise NotImplementedError("Implement in Stage 6")


def top_k_overlap(
    importance_dfs: dict[str, pd.DataFrame],
    k: int,
) -> pd.DataFrame:
    """Compute pairwise Jaccard overlap of top-k features across settings.

    Parameters
    ----------
    importance_dfs:
        Mapping of setting name → importance DataFrame (from
        permutation_importance).
    k:
        Number of top features to compare.

    Returns
    -------
    pd.DataFrame
        Pairwise Jaccard matrix.
    """
    raise NotImplementedError("Implement in Stage 6")


def spearman_rank_correlation(
    importance_dfs: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute pairwise Spearman rank correlation of importance rankings.

    Parameters
    ----------
    importance_dfs:
        Mapping of setting name → importance DataFrame.

    Returns
    -------
    pd.DataFrame
        Pairwise Spearman correlation matrix.
    """
    raise NotImplementedError("Implement in Stage 6")


if __name__ == "__main__":
    pass
