"""
evaluate_models.py
==================
Evaluates trained model pipelines on a given split (Stages 4-5).

Metrics reported for every evaluation set (per AGENTS.md §3.4):
- Precision, Recall, F1
- PR-AUC  (reported alongside phishing prevalence of the evaluation set)
- ROC-AUC
- False-Negative Rate (FNR)
- False-Positive Rate (FPR)
- Confusion matrix
- TPR at 1% FPR  (headline metric for cross-set comparison)

Threshold selection:
- Thresholds are selected on VALIDATION DATA ONLY, using the rule
  approved by the user (D3), before any test-set file is opened.
- Frozen thresholds are written to results/frozen/ before test evaluation.

Test sets must not be read before the model and threshold for that
experiment are frozen and written to results/frozen/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def evaluate_on_split(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    split_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on one data split and save results.

    Parameters
    ----------
    pipeline:
        Fitted scikit-learn Pipeline (must expose predict_proba or
        decision_function).
    X:
        Feature matrix.
    y:
        True binary labels (1 = phishing).
    threshold:
        Decision threshold (frozen before test evaluation).
    split_name:
        Short label for output filenames (e.g. 'e1_test', 'e2_val').
    output_dir:
        Directory to write result CSV and confusion matrix JSON.

    Returns
    -------
    dict
        All metrics listed in the module docstring.
    """
    raise NotImplementedError("Implement in Stage 4")


def select_threshold(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    rule: str,
) -> float:
    """Select a decision threshold on validation data using the approved rule.

    Must be called before any test-set data is read.

    Parameters
    ----------
    pipeline:
        Fitted pipeline.
    X_val:
        Validation feature matrix.
    y_val:
        Validation labels.
    rule:
        Threshold rule string from config/protocol.yaml (D3).
        Supported values to be implemented per user's decision.

    Returns
    -------
    float
        Selected threshold.
    """
    raise NotImplementedError("Implement in Stage 4")


def freeze_threshold(
    model_name: str,
    experiment_id: str,
    threshold: float,
    frozen_dir: Path,
) -> Path:
    """Write a frozen threshold record to results/frozen/ before test evaluation.

    Parameters
    ----------
    model_name:
        E.g. 'random_forest'.
    experiment_id:
        E.g. 'e1', 'e2'.
    threshold:
        The threshold value to freeze.
    frozen_dir:
        Path to results/frozen/.

    Returns
    -------
    Path
        Path of the written JSON file.
    """
    raise NotImplementedError("Implement in Stage 4")


def tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Return the TPR at the given FPR level on the ROC curve.

    Parameters
    ----------
    y_true:
        True binary labels.
    y_score:
        Continuous prediction scores.
    target_fpr:
        Target FPR level (default 0.01 = 1%).

    Returns
    -------
    float
        TPR at the closest FPR ≤ target_fpr.
    """
    raise NotImplementedError("Implement in Stage 4")


if __name__ == "__main__":
    pass
