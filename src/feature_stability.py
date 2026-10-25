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
from scipy import stats
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.evaluate_models import get_prediction_scores


def permutation_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_repeats: int = 5,
    random_seed: int = 42,
    split_name: str = "val",
    output_dir: Path | str | None = None,
    max_eval_samples: int = 20000,
) -> pd.DataFrame:
    """Compute permutation importance for one model on one split.

    Uses PR-AUC (average_precision_score) as the primary scoring metric.
    If X is larger than max_eval_samples, evaluates on a stratified subsample
    to ensure bounded runtime and respect RAM limits.

    Parameters
    ----------
    pipeline:
        Fitted Pipeline.
    X:
        Feature matrix (validation split).
    y:
        True labels.
    n_repeats:
        Number of permutation repeats per feature.
    random_seed:
        Fixed seed for reproducibility.
    split_name:
        Setting name for identification.
    output_dir:
        Optional directory to write results.
    max_eval_samples:
        Maximum sample size evaluated for permutation importance.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature, mean_importance, std_importance, rank.
    """
    rng = np.random.default_rng(random_seed)
    y_arr = np.asarray(y)

    # Subsample if necessary for efficiency
    if len(X) > max_eval_samples:
        pos_idx = np.where(y_arr == 1)[0]
        neg_idx = np.where(y_arr == 0)[0]
        n_pos = int(max_eval_samples * (len(pos_idx) / len(y_arr)))
        n_neg = max_eval_samples - n_pos

        sampled_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
        sampled_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
        sample_indices = np.concatenate([sampled_pos, sampled_neg])
        rng.shuffle(sample_indices)

        X_eval = X.iloc[sample_indices].copy().reset_index(drop=True)
        y_eval = y_arr[sample_indices]
    else:
        X_eval = X.copy().reset_index(drop=True)
        y_eval = y_arr

    # Compute baseline PR-AUC
    baseline_scores = get_prediction_scores(pipeline, X_eval)
    baseline_prauc = float(average_precision_score(y_eval, baseline_scores))

    feature_cols = [c for c in X_eval.columns if c not in ("label", "registered_domain")]
    results = []

    for col in feature_cols:
        orig_values = X_eval[col].to_numpy().copy()
        repeat_drops = []

        for r in range(n_repeats):
            # Permute the column in place
            permuted = rng.permutation(orig_values)
            X_eval[col] = permuted

            scores_perm = get_prediction_scores(pipeline, X_eval)
            prauc_perm = float(average_precision_score(y_eval, scores_perm))
            drop = baseline_prauc - prauc_perm
            repeat_drops.append(drop)

        # Restore original values
        X_eval[col] = orig_values

        mean_drop = float(np.mean(repeat_drops))
        std_drop = float(np.std(repeat_drops))
        results.append({
            "split_name": split_name,
            "feature": col,
            "mean_importance": round(mean_drop, 6),
            "std_importance": round(std_drop, 6),
        })

    df = pd.DataFrame(results)
    df.sort_values(by="mean_importance", ascending=False, inplace=True)
    df["rank"] = range(1, len(df) + 1)
    df.reset_index(drop=True, inplace=True)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path / f"permutation_importance_{split_name}.csv", index=False)

    return df


def top_k_overlap(
    importance_dfs: dict[str, pd.DataFrame],
    k: int = 5,
) -> pd.DataFrame:
    """Compute pairwise Jaccard overlap of top-k features across settings.

    Parameters
    ----------
    importance_dfs:
        Mapping of setting name → importance DataFrame.
    k:
        Number of top features to compare.

    Returns
    -------
    pd.DataFrame
        Pairwise Jaccard similarity matrix.
    """
    settings = list(importance_dfs.keys())
    top_k_sets: dict[str, set[str]] = {}

    for s, df in importance_dfs.items():
        sorted_df = df.sort_values(by="mean_importance", ascending=False)
        top_k_sets[s] = set(sorted_df["feature"].head(k))

    matrix = pd.DataFrame(index=settings, columns=settings, dtype=float)
    for s1 in settings:
        for s2 in settings:
            set1 = top_k_sets[s1]
            set2 = top_k_sets[s2]
            intersection = len(set1.intersection(set2))
            union = len(set1.union(set2))
            jaccard = intersection / union if union > 0 else 0.0
            matrix.loc[s1, s2] = round(jaccard, 4)

    return matrix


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
        Pairwise Spearman correlation matrix across all features.
    """
    settings = list(importance_dfs.keys())
    matrix = pd.DataFrame(index=settings, columns=settings, dtype=float)

    for s1 in settings:
        for s2 in settings:
            df1 = importance_dfs[s1].set_index("feature")["rank"]
            df2 = importance_dfs[s2].set_index("feature")["rank"]
            common = df1.index.intersection(df2.index)
            if len(common) < 2:
                corr = 0.0
            else:
                corr, _ = stats.spearmanr(df1.loc[common], df2.loc[common])
            matrix.loc[s1, s2] = round(float(corr), 4)

    return matrix
