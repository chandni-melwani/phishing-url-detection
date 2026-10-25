"""
predict.py
==========
Single-URL prediction entry point used by the Streamlit dashboard (Stage 8).

Pipeline:
1. Accept a raw URL string.
2. Canonicalize it (via preprocessing.canonicalize_url).
3. Extract features (via feature_extraction.extract_features).
4. Score with the saved final model Pipeline.
5. Apply the frozen threshold to produce a binary decision.
6. Return score, decision, extracted features, and explanation.

Network-safety contract (non-negotiable):
- This module NEVER fetches, opens, resolves (DNS), or renders the URL.
- tldextract is used with TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True).
- No imports of requests, httpx, aiohttp, dnspython, or any HTTP client.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

# Ensure project root on path for src imports
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.explain import load_feature_config
from src.feature_extraction import extract_features
from src.preprocessing import canonicalize_url

DISCLAIMER = (
    "This is a URL-based machine-learning risk assessment. "
    "It is not a guarantee that a site is safe or malicious. "
    "Always verify with additional sources before taking action."
)


def predict_url(
    url: str,
    pipeline: Pipeline,
    threshold: float,
    feature_config: dict[str, Any],
    explainer: Any | None = None,
    raw_feature_names: list[str] | None = None,
    raw_to_trans_indices: dict[str, list[int]] | None = None,
    top_n_explanations: int = 5,
) -> dict[str, Any]:
    """Score a single URL and return a structured prediction result.

    Parameters
    ----------
    url:
        Raw URL string submitted by the user.
        Treated as an inert string — never fetched or resolved.
    pipeline:
        Loaded final model Pipeline from models/.
    threshold:
        Frozen decision threshold from results/frozen/.
    feature_config:
        Feature configuration loaded from config/features.yaml.
    explainer:
        Optional shap.TreeExplainer (built by src.explain.build_shap_explainer).
    raw_feature_names:
        Ordered list of raw feature names (required if explainer provided).
    raw_to_trans_indices:
        Column index mapping (required if explainer provided).
    top_n_explanations:
        Number of top feature contributions to include.

    Returns
    -------
    dict with keys:
        'url'          : str   (the input URL)
        'score'        : float (model's phishing probability / score)
        'label'        : int   (1 = phishing, 0 = legitimate)
        'features'     : dict  (feature name → value)
        'explanations' : list  (top-N contribution dicts from explain.py, or [])
        'disclaimer'   : str   (mandatory warning text)
    """
    # Step 1: canonicalize (inert, no network calls)
    canonical = canonicalize_url(url)

    # Step 2: extract features → single-row DataFrame
    feat_dict = extract_features(canonical, feature_config)
    feature_row = pd.DataFrame([feat_dict])

    # Step 3: score with the pipeline
    score = float(pipeline.predict_proba(feature_row)[0, 1])
    label = int(score >= threshold)

    # Step 4: build explanation if explainer is available
    explanations: list[dict[str, Any]] = []
    if explainer is not None and raw_feature_names is not None and raw_to_trans_indices is not None:
        from src.explain import explain_prediction
        try:
            expl = explain_prediction(
                pipeline=pipeline,
                explainer=explainer,
                feature_vector=feature_row,
                raw_feature_names=raw_feature_names,
                raw_to_trans_indices=raw_to_trans_indices,
                feature_config=feature_config,
                top_n=top_n_explanations,
            )
            explanations = expl.get("top_contributions", [])
        except Exception:
            explanations = []

    return {
        "url": url,
        "canonical_url": canonical,
        "score": score,
        "label": label,
        "features": feat_dict,
        "explanations": explanations,
        "disclaimer": DISCLAIMER,
    }
