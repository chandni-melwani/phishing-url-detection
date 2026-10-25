"""
test_predict.py
===============
Unit tests for Stage 8 predict module:
- Deterministic feature extraction and canonicalization integration
- Probability output, thresholding, and label prediction
- Structure and schema of predict_url output dictionary
- Handling of edge cases (empty strings, punycode, IP hostnames)
- Explanations integration when explainer is provided
- Mandatory disclaimer presence
"""

from pathlib import Path
import joblib
import pandas as pd
import pytest

from src.explain import load_feature_config
from src.predict import DISCLAIMER, predict_url


@pytest.fixture(scope="module")
def loaded_pipeline():
    model_path = Path("models/e2_xgboost.joblib")
    if not model_path.exists():
        pytest.skip(f"Model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def feature_config():
    return load_feature_config()


@pytest.fixture(scope="module")
def shap_components(loaded_pipeline):
    bg_path = Path("results/tables/shap_background_sample.parquet")
    if not bg_path.exists():
        pytest.skip("SHAP background sample not found")
    from src.explain import build_shap_explainer
    bg_df = pd.read_parquet(bg_path)
    explainer, raw_names, mapping = build_shap_explainer(loaded_pipeline, bg_df)
    return explainer, raw_names, mapping


class TestPredictModule:
    def test_predict_url_schema(self, loaded_pipeline, feature_config):
        url = "https://example.com/login-verify-account"
        threshold = 0.394522
        res = predict_url(url, loaded_pipeline, threshold, feature_config)

        assert "url" in res
        assert res["url"] == url
        assert "canonical_url" in res
        assert "score" in res
        assert isinstance(res["score"], float)
        assert 0.0 <= res["score"] <= 1.0
        assert "label" in res
        assert res["label"] in (0, 1)
        assert res["label"] == int(res["score"] >= threshold)
        assert "features" in res
        assert len(res["features"]) == 28
        assert res["disclaimer"] == DISCLAIMER

    def test_predict_url_with_shap(self, loaded_pipeline, feature_config, shap_components):
        explainer, raw_names, mapping = shap_components
        url = "http://192.168.1.1/admin/login.php?user=root"
        threshold = 0.394522
        res = predict_url(
            url,
            loaded_pipeline,
            threshold,
            feature_config,
            explainer=explainer,
            raw_feature_names=raw_names,
            raw_to_trans_indices=mapping,
            top_n_explanations=5,
        )

        assert len(res["explanations"]) <= 5
        assert len(res["explanations"]) > 0
        for item in res["explanations"]:
            assert "feature" in item
            assert "value" in item
            assert "contribution" in item
            assert "direction" in item
            assert "reason" in item

    def test_edge_cases(self, loaded_pipeline, feature_config):
        threshold = 0.394522
        test_urls = [
            "https://xn--80ak6aa92e.com/test", # punycode
            "http://127.0.0.1:8080/path",     # IP with port
            "https://sub.sub2.example.co.uk/a/b/c?x=1&y=2#frag", # deep path with params and fragment
            "https://a.com/",                 # minimal URL
        ]
        for u in test_urls:
            res = predict_url(u, loaded_pipeline, threshold, feature_config)
            assert isinstance(res["score"], float)
            assert res["label"] in (0, 1)
            assert len(res["features"]) == 28
