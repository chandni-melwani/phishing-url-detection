"""
test_explain.py
===============
Unit tests for Stage 7 explainability module:
- Raw feature count verification (28 features)
- SHAP TreeExplainer construction and output space
- Exact additivity verification in raw margin space
- One-hot aggregation consistency
- Directional plain-language templating and disclaimer
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.explain import (
    DISCLAIMER_TEXT,
    aggregate_feature_contributions,
    build_raw_to_transformed_mapping,
    build_shap_explainer,
    explain_prediction,
    load_feature_config,
    load_shap_background_sample,
)


@pytest.fixture(scope="module")
def loaded_pipeline():
    model_path = Path("models/e2_xgboost.joblib")
    if not model_path.exists():
        pytest.skip(f"Model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def background_sample():
    try:
        return load_shap_background_sample()
    except FileNotFoundError:
        feat_path = Path("data/processed/features/e2_train_features.parquet")
        if not feat_path.exists():
            pytest.skip("Neither shap_background_sample nor e2_train_features found")
        df = pd.read_parquet(feat_path)
        feature_cols = [c for c in df.columns if c not in ("label", "registered_domain")]
        return df[feature_cols].sample(n=50, random_state=42).reset_index(drop=True)



class TestExplainabilityPipeline:
    def test_feature_count_resolution(self, background_sample):
        # Resolves the 26-vs-28 feature discrepancy: exactly 28 raw features in model input schema
        assert len(background_sample.columns) == 28
        assert "tld_category" in background_sample.columns
        assert "label" not in background_sample.columns
        assert "registered_domain" not in background_sample.columns

    def test_build_raw_to_transformed_mapping(self, loaded_pipeline):
        preprocessor = loaded_pipeline.named_steps["preprocessor"]
        raw_names, mapping = build_raw_to_transformed_mapping(preprocessor)

        assert len(raw_names) == 28
        assert "tld_category" in mapping
        # tld_category has multiple one-hot columns (e.g. 22 categories)
        assert len(mapping["tld_category"]) > 1

        # Numerical features must map to exactly 1 transformed column
        assert len(mapping["url_length"]) == 1
        assert len(mapping["path_length"]) == 1

        # Total transformed columns count should equal 49 (27 num + 22 cat)
        total_mapped = sum(len(indices) for indices in mapping.values())
        assert total_mapped == len(preprocessor.get_feature_names_out())

    def test_shap_explainer_and_exact_additivity(self, loaded_pipeline, background_sample):
        explainer, raw_names, mapping = build_shap_explainer(loaded_pipeline, background_sample)
        assert explainer is not None
        assert isinstance(float(explainer.expected_value), float)

        preprocessor = loaded_pipeline.named_steps["preprocessor"]
        classifier = loaded_pipeline.named_steps["classifier"]

        # Test single row prediction
        row = background_sample.iloc[[0]]
        Xt_row = preprocessor.transform(row)

        raw_margin = float(classifier.predict(Xt_row, output_margin=True)[0])
        sv = explainer(Xt_row)
        sv_row = sv.values[0]

        # Additivity in transformed space: sum(phi_k) + expected_value == raw_margin
        sum_transformed = float(np.sum(sv_row)) + float(explainer.expected_value)
        assert abs(sum_transformed - raw_margin) < 1e-4

        # Additivity in aggregated raw feature space: sum(phi_raw) + expected_value == raw_margin
        raw_contribs = aggregate_feature_contributions(sv_row, raw_names, mapping)
        assert len(raw_contribs) == 28
        sum_aggregated = float(sum(raw_contribs.values())) + float(explainer.expected_value)
        assert abs(sum_aggregated - raw_margin) < 1e-4

    def test_explain_prediction_payload_and_disclaimer(self, loaded_pipeline, background_sample):
        explainer, raw_names, mapping = build_shap_explainer(loaded_pipeline, background_sample)
        config = load_feature_config()

        row = background_sample.iloc[[0]]
        explanation = explain_prediction(
            pipeline=loaded_pipeline,
            explainer=explainer,
            feature_vector=row,
            raw_feature_names=raw_names,
            raw_to_trans_indices=mapping,
            feature_config=config,
            top_n=5,
        )

        assert explanation["output_space"] == "raw_margin (log-odds)"
        assert explanation["additivity_verified"] is True
        assert explanation["additivity_error"] < 1e-4
        assert len(explanation["top_contributions"]) <= 5
        assert explanation["disclaimer"] == DISCLAIMER_TEXT

        for item in explanation["top_contributions"]:
            assert "feature" in item
            assert "value" in item
            assert "contribution" in item
            assert "direction" in item
            assert "reason" in item

            if item["contribution"] > 0:
                assert item["direction"] == "increases risk"
            else:
                assert item["direction"] == "decreases risk"

            # Check that reason is non-empty and cautionary
            assert len(item["reason"]) > 10
            assert "proof" not in item["reason"].lower()

    def test_load_shap_background_sample_csv(self):
        csv_path = Path("results/tables/shap_background_sample.csv")
        assert csv_path.exists(), "shap_background_sample.csv must exist"
        df = pd.read_csv(csv_path)
        assert len(df) == 300, f"Expected 300 rows, got {len(df)}"
        assert len(df.columns) == 28, f"Expected 28 raw features, got {len(df.columns)}"
        assert "tld_category" in df.columns
        for forbidden in ("url", "label", "registered_domain", "date", "source_id"):
            assert forbidden not in df.columns

    def test_csv_fallback_when_parquet_missing(self, tmp_path):
        # Create a mock directory with ONLY the CSV background sample
        tables_dir = tmp_path / "results" / "tables"
        tables_dir.mkdir(parents=True)
        csv_source = Path("results/tables/shap_background_sample.csv")
        csv_target = tables_dir / "shap_background_sample.csv"
        csv_target.write_bytes(csv_source.read_bytes())

        # Verify load_shap_background_sample successfully loads the CSV
        loaded = load_shap_background_sample(tmp_path)
        assert isinstance(loaded, pd.DataFrame)
        assert len(loaded) == 300
        assert len(loaded.columns) == 28

    def test_local_explanation_from_csv_background(self, loaded_pipeline):
        csv_path = Path("results/tables/shap_background_sample.csv")
        if not csv_path.exists():
            pytest.skip("shap_background_sample.csv not found")
        df_csv = pd.read_csv(csv_path)
        explainer, raw_names, mapping = build_shap_explainer(loaded_pipeline, df_csv)
        assert explainer is not None

        config = load_feature_config()
        row = df_csv.iloc[[0]]
        explanation = explain_prediction(
            pipeline=loaded_pipeline,
            explainer=explainer,
            feature_vector=row,
            raw_feature_names=raw_names,
            raw_to_trans_indices=mapping,
            feature_config=config,
            top_n=5,
        )

        assert explanation["additivity_verified"] is True
        assert explanation["additivity_error"] < 1e-4
        assert len(explanation["top_contributions"]) == 5
        assert explanation["disclaimer"] == DISCLAIMER_TEXT
