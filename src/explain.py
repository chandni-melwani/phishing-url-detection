"""
explain.py
==========
Per-prediction explanation module (Stage 7).

For tree-based models: SHAP values (TreeExplainer).
For linear models: coefficient × feature value, with sign indicating direction.

Each explanation returns the top 3-5 contributing features with:
- Feature name
- Feature value for this URL
- Contribution direction (increases / decreases phishing score)
- Plain-language reason (templated from config/features.yaml)

Wording must make clear that explanations describe what the model used,
not proof that a site is malicious or safe.

This module is used both in standalone analysis (Stage 7) and in the
Streamlit dashboard (Stage 8). It makes NO network calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def explain_prediction(
    pipeline: Pipeline,
    feature_vector: pd.DataFrame,
    model_type: str,
    config: dict[str, Any],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top-N feature contributions for a single URL prediction.

    Parameters
    ----------
    pipeline:
        Fitted Pipeline (must be the final selected model).
    feature_vector:
        Single-row DataFrame of extracted features.
    model_type:
        One of 'tree' (SHAP) or 'linear' (coefficient × value).
    config:
        Feature configuration for plain-language reason templates.
    top_n:
        Number of top contributing features to return.

    Returns
    -------
    list of dicts, each with keys:
        'feature', 'value', 'contribution', 'direction', 'reason'.
    """
    raise NotImplementedError("Implement in Stage 7")


def build_shap_explainer(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
) -> Any:
    """Build and return a SHAP TreeExplainer for a tree-based pipeline.

    Parameters
    ----------
    pipeline:
        Fitted tree-based Pipeline.
    X_background:
        Small background sample (benign URLs from training set).

    Returns
    -------
    shap.TreeExplainer instance.
    """
    raise NotImplementedError("Implement in Stage 7")


if __name__ == "__main__":
    pass
