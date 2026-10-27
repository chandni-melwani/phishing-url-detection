"""
explain.py
==========
Per-prediction explanation module (Stage 7).

Explains the frozen final XGBoost model using SHAP (TreeExplainer):
- Uses a bounded, reproducible 300-row background sample from authorized
  development training data (e2_train) with fixed seed 42.
- Operates in the exact output space used by TreeExplainer (raw margin / log-odds),
  verifying exact additivity against the XGBoost raw margin.
- Aggregates one-hot encoded categories (e.g. tld_category) back to their parent
  raw feature, preserving additivity across the 28 raw features.
- Maps top contributing features to directional, cautious plain-language reason templates
  from config/features.yaml.
- Appends the mandatory academic/security disclaimer.

Network-safety contract:
- Operates purely on inert feature vectors. NEVER makes network requests or DNS calls.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.pipeline import Pipeline


DISCLAIMER_TEXT = (
    "These reasons describe what the machine learning model used to reach its risk score; "
    "they are an automated ML risk assessment and not forensic proof that a site is malicious or safe."
)


def load_feature_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load feature configuration and plain-language templates from config/features.yaml."""
    if config_path is None:
        config_path = Path("config/features.yaml")
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Feature config not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_shap_background_sample(base_dir: Path | str | None = None) -> pd.DataFrame:
    """Load the reproducible SHAP background sample with Parquet/CSV fallback.

    Checks:
    1. results/tables/shap_background_sample.parquet (local high-efficiency cache)
    2. results/tables/shap_background_sample.csv (tracked repository format)

    Parameters
    ----------
    base_dir:
        Optional root directory. Defaults to current directory.

    Returns
    -------
    pd.DataFrame:
        Background sample with 28 raw URL feature columns.

    Raises
    ------
    FileNotFoundError:
        If neither .parquet nor .csv exists.
    """
    root = Path(base_dir) if base_dir is not None else Path(".")
    parquet_path = root / "results" / "tables" / "shap_background_sample.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    csv_path = root / "results" / "tables" / "shap_background_sample.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError(
        f"SHAP background sample not found in {root / 'results' / 'tables'} "
        "(neither shap_background_sample.parquet nor shap_background_sample.csv exists)."
    )


def build_raw_to_transformed_mapping(preprocessor: Any) -> tuple[list[str], dict[str, list[int]]]:

    """Construct index mapping from transformed one-hot columns back to raw features.

    Parameters
    ----------
    preprocessor:
        Fitted ColumnTransformer from the model Pipeline.

    Returns
    -------
    tuple of:
        - raw_feature_names: list of canonical 28 raw feature names in order.
        - mapping: dict mapping raw feature name -> list of transformed column indices.
    """
    transformed_names = list(preprocessor.get_feature_names_out())
    mapping = defaultdict(list)

    for idx, col in enumerate(transformed_names):
        if col.startswith("num__"):
            raw_name = col[len("num__"):]
        elif col.startswith("cat__tld_category"):
            raw_name = "tld_category"
        else:
            raw_name = col
        mapping[raw_name].append(idx)

    # Preserve stable order of raw features
    raw_feature_names = list(mapping.keys())
    return raw_feature_names, dict(mapping)


def build_shap_explainer(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
) -> tuple[shap.TreeExplainer, list[str], dict[str, list[int]]]:
    """Build and return a SHAP TreeExplainer for the fitted tree-based pipeline.

    Parameters
    ----------
    pipeline:
        Fitted model Pipeline (e.g. models/e2_xgboost.joblib).
    X_background:
        Reproducible background sample DataFrame (raw 28 features).

    Returns
    -------
    tuple of:
        - explainer: shap.TreeExplainer initialized on preprocessed background.
        - raw_feature_names: ordered list of 28 raw features.
        - raw_to_trans_indices: column index mapping.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform background sample using fitted preprocessor
    feature_cols = [c for c in X_background.columns if c not in ("label", "registered_domain")]
    X_bg_features = X_background[feature_cols]
    Xt_background = preprocessor.transform(X_bg_features)

    # Initialize TreeExplainer in raw margin space
    explainer = shap.TreeExplainer(classifier, data=Xt_background)
    raw_feature_names, raw_to_trans_indices = build_raw_to_transformed_mapping(preprocessor)

    return explainer, raw_feature_names, raw_to_trans_indices


def aggregate_feature_contributions(
    shap_values_row: np.ndarray,
    raw_feature_names: list[str],
    raw_to_trans_indices: dict[str, list[int]],
) -> dict[str, float]:
    """Aggregate transformed SHAP values back to the 28 raw feature names.

    Preserves exact sum: sum(raw_attributions) == sum(transformed_attributions).
    """
    raw_contributions: dict[str, float] = {}
    for feat in raw_feature_names:
        indices = raw_to_trans_indices[feat]
        raw_contributions[feat] = float(np.sum(shap_values_row[indices]))
    return raw_contributions


def explain_prediction(
    pipeline: Pipeline,
    explainer: shap.TreeExplainer,
    feature_vector: pd.DataFrame,
    raw_feature_names: list[str],
    raw_to_trans_indices: dict[str, list[int]],
    feature_config: dict[str, Any] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Return top-N feature contributions for a single URL prediction.

    Parameters
    ----------
    pipeline:
        Fitted final model Pipeline.
    explainer:
        Fitted shap.TreeExplainer instance.
    feature_vector:
        Single-row DataFrame with the raw 28 features.
    raw_feature_names:
        Ordered list of raw features.
    raw_to_trans_indices:
        Column index mapping.
    feature_config:
        Optional loaded config/features.yaml with reason templates.
    top_n:
        Number of top contributing features to return (default 5).

    Returns
    -------
    dict with prediction score, base value, additivity check, and top-N reasons.
    """
    if feature_config is None:
        feature_config = load_feature_config()

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Filter to raw feature columns
    feature_cols = [c for c in raw_feature_names if c in feature_vector.columns]
    X_row = feature_vector[feature_cols].iloc[[0]]

    # Transform through pipeline preprocessor
    Xt = preprocessor.transform(X_row)

    # Compute model outputs in raw margin (log-odds) and probability spaces
    raw_margin = float(classifier.predict(Xt, output_margin=True)[0])
    prob = float(pipeline.predict_proba(X_row)[0, 1])

    # Compute SHAP values
    sv = explainer(Xt)
    sv_row = sv.values[0]
    base_value = float(explainer.expected_value)

    # Aggregate transformed columns back to raw features
    raw_contributions = aggregate_feature_contributions(
        sv_row, raw_feature_names, raw_to_trans_indices
    )

    # Verify additivity in raw margin space: sum(contributions) + base_value == raw_margin
    sum_contributions = sum(raw_contributions.values())
    additivity_error = abs((base_value + sum_contributions) - raw_margin)

    # Sort features by absolute contribution magnitude descending
    sorted_features = sorted(
        raw_contributions.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    templates = feature_config.get("plain_language_templates", {})
    reasons_map = templates.get("reasons", {})
    disclaimer = templates.get("disclaimer", DISCLAIMER_TEXT)

    top_reasons = []
    for feat, contrib in sorted_features[:top_n]:
        val = X_row.iloc[0][feat] if feat in X_row.columns else None
        direction = "increases risk" if contrib > 0 else "decreases risk"

        # Template lookup — pick increase vs decrease key based on SHAP sign.
        feat_template = reasons_map.get(feat, {})
        if contrib > 0:
            reason_text = feat_template.get("increase", f"Elevated {feat} increases model risk score.")
        else:
            reason_text = feat_template.get("decrease", f"Normal or low {feat} decreases model risk score.")

        # For numeric length/count features, produce value-aware reason text so that
        # the displayed explanation accurately reflects what the actual value conveys.
        # This prevents misleading text like "Compact path" when path_length=282.
        _length_count_features = {
            "path_length", "url_length", "host_length", "query_length",
            "subdomain_count", "dot_count", "hyphen_count_host",
            "hyphen_count_total", "slash_count", "digit_count",
            "longest_digit_run", "path_depth", "query_param_count",
            "at_count", "question_count", "equals_count",
            "ampersand_count", "percent_count",
        }
        if feat in _length_count_features and val is not None:
            try:
                num_val = float(val)
                feat_display = feat.replace("_", " ")
                if contrib > 0:
                    reason_text = f"Observed {feat_display} of {val} increases the model's risk score."
                else:
                    reason_text = f"Observed {feat_display} of {val} decreases the model's risk score."
            except (TypeError, ValueError):
                pass  # keep template text for non-numeric

        if isinstance(val, (np.integer, int)):
            clean_val = int(val)
        elif isinstance(val, (np.floating, float)):
            clean_val = round(float(val), 4)
        elif val is not None and pd.isna(val):
            clean_val = None
        else:
            clean_val = str(val) if val is not None else None

        top_reasons.append({
            "feature": feat,
            "value": clean_val,
            "contribution": round(contrib, 4),
            "direction": direction,
            "reason": reason_text,
        })

    return {
        "output_space": "raw_margin (log-odds)",
        "base_value": round(base_value, 4),
        "raw_margin": round(raw_margin, 4),
        "probability": round(prob, 4),
        "additivity_verified": bool(additivity_error < 1e-4),
        "additivity_error": round(additivity_error, 7),
        "top_contributions": top_reasons,
        "disclaimer": disclaimer,
    }
