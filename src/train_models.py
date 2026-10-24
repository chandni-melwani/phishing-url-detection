"""
train_models.py
===============
Trains all six supervised models for a given experiment (Stage 4).

Models:
- Logistic Regression  (requires feature scaling)
- LinearSVC            (requires feature scaling; calibration method per D-decision)
- KNN                  (requires feature scaling; subsample per D4)
- Decision Tree
- Random Forest
- XGBoost

Rules:
- Hyperparameter search uses only the training portion; validation data
  is used only for final model selection, not inside the search loop.
- Scalers and encoders are fitted on training data only, inside
  scikit-learn Pipelines.
- Fixed random seed from config/models.yaml.
- KNN training and inference cost is measured on a subsample FIRST;
  user decides (D4) whether KNN runs on a subsample in all experiments.
- LinearSVC calibration method decided before training (see config/models.yaml).
- Isolation Forest is a gated extension; it is NOT trained here.
  See AGENTS.md §5 for the gate condition.
- Trained pipelines are saved to models/ as joblib files.
- Hyperparameter search spaces must be approved by the user before this
  module is called for the first time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    models_dir: Path,
    experiment_id: str,
) -> dict[str, Pipeline]:
    """Train all six supervised models and save them to disk.

    Parameters
    ----------
    X_train:
        Feature matrix for the training set.
    y_train:
        Binary labels (1 = phishing) for the training set.
    config:
        Model configuration loaded from config/models.yaml.
    models_dir:
        Directory to save fitted Pipeline objects.
    experiment_id:
        Short identifier (e.g. 'e1', 'e2') used in saved filenames.

    Returns
    -------
    dict
        Model name → fitted Pipeline.
    """
    raise NotImplementedError("Implement in Stage 4")


def measure_knn_cost(
    X_sample: pd.DataFrame,
    y_sample: pd.Series,
    config: dict[str, Any],
) -> dict[str, float]:
    """Measure KNN training and inference cost on a subsample.

    Called before D4 decision. Results reported to the user.

    Parameters
    ----------
    X_sample:
        Stratified subsample of the training feature matrix.
    y_sample:
        Corresponding labels.
    config:
        Model configuration loaded from config/models.yaml.

    Returns
    -------
    dict
        Keys: 'train_time_s', 'inference_latency_median_ms',
              'inference_latency_p95_ms', 'subsample_size'.
    """
    raise NotImplementedError("Implement in Stage 4")


if __name__ == "__main__":
    pass
