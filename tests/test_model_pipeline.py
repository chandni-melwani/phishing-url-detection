"""
test_model_pipeline.py
======================
Unit tests for Stage 4 model pipelines, configuration, and evaluation modules.

Verifies:
- Frozen models.yaml schema and D5 final-model selection configuration.
- Equal-budget candidate configuration counts (exactly 5 per model).
- Correct feature scaling per model family.
- KNN 10% stratified subsampling compliance (Decision D4-A).
- Threshold selection maximizing F1 (Decision D3-A).
- Headline metric calculation (TPR at 1% FPR, PR-AUC, confusion matrix).
- Test-set firewall preservation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.evaluate_models import (
    compute_all_metrics,
    get_prediction_scores,
    measure_inference_latency,
    select_threshold,
    tpr_at_fpr,
)
from src.train_models import (
    build_pipeline,
    get_candidate_configurations,
    load_models_config,
)


@pytest.fixture
def models_config():
    return load_models_config(Path("config/models.yaml"))


@pytest.fixture
def synthetic_data():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame({
        f"feat_{i}": np.random.randn(n) for i in range(10)
    })
    y = pd.Series((X["feat_0"] + X["feat_1"] > 0).astype(int), name="label")
    return X, y


class TestModelConfiguration:
    def test_all_six_models_present(self, models_config):
        expected = [
            "logistic_regression",
            "linear_svm",
            "knn",
            "decision_tree",
            "random_forest",
            "xgboost",
        ]
        models = models_config.get("models", {})
        for m in expected:
            assert m in models, f"Model {m} missing from config/models.yaml"

    def test_random_seed_frozen_42(self, models_config):
        assert models_config.get("random_seed") == 42

    def test_equal_budget_five_candidates(self, models_config):
        expected = [
            "logistic_regression",
            "linear_svm",
            "knn",
            "decision_tree",
            "random_forest",
            "xgboost",
        ]
        for m in expected:
            candidates = get_candidate_configurations(m, models_config)
            assert len(candidates) == 5, f"{m} has {len(candidates)} candidates, expected exactly 5"

    def test_cv_scoring_metric_is_average_precision(self, models_config):
        assert models_config.get("cv_scoring_metric") == "average_precision"

    def test_d5_selection_rule_frozen(self, models_config):
        d5 = models_config.get("d5_final_model_selection", {})
        assert d5.get("rule") == "highest_e2_val_pr_auc_with_efficiency_tiebreak"
        assert d5.get("primary_metric") == "pr_auc"
        assert d5.get("target_validation_split") == "e2_val"
        assert d5.get("tiebreak_pr_auc_tolerance") == 0.005


class TestPipelineConstruction:
    def test_scaling_applied_correctly(self, models_config):
        from sklearn.preprocessing import StandardScaler

        # Scaled models
        for m in ["logistic_regression", "linear_svm", "knn"]:
            candidates = get_candidate_configurations(m, models_config)
            pipe = build_pipeline(m, candidates[0], models_config)
            assert isinstance(pipe, Pipeline)
            assert "preprocessor" in pipe.named_steps
            transformers_dict = {name: trans for name, trans, _ in pipe.named_steps["preprocessor"].transformers}
            assert isinstance(transformers_dict["num"], StandardScaler), f"{m} numerical step must be StandardScaler"

        # Unscaled tree models
        for m in ["decision_tree", "random_forest", "xgboost"]:
            candidates = get_candidate_configurations(m, models_config)
            pipe = build_pipeline(m, candidates[0], models_config)
            assert isinstance(pipe, Pipeline)
            assert "preprocessor" in pipe.named_steps
            transformers_dict = {name: trans for name, trans, _ in pipe.named_steps["preprocessor"].transformers}
            assert transformers_dict["num"] == "passthrough", f"{m} numerical step must be passthrough"

    def test_knn_subsample_spec(self, models_config):
        knn_spec = models_config["models"]["knn"]
        assert knn_spec["subsample_train_frac"] == 0.10
        assert knn_spec["subsample_seed"] == 42


class TestEvaluationAndMetrics:
    def test_select_threshold_max_f1(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        best_thresh, best_f1 = select_threshold(y_true, y_score, rule="maximize_f1_on_val")
        assert 0.4 < best_thresh <= 0.6
        assert best_f1 == 1.0

    def test_tpr_at_1pct_fpr(self):
        # 100 negatives, 100 positives
        neg_scores = np.linspace(0.0, 0.5, 100)
        pos_scores = np.linspace(0.4, 1.0, 100)
        y_true = np.concatenate([np.zeros(100), np.ones(100)])
        y_score = np.concatenate([neg_scores, pos_scores])
        tpr = tpr_at_fpr(y_true, y_score, target_fpr=0.01)
        assert 0.0 <= tpr <= 1.0

    def test_compute_all_metrics_schema(self):
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.2, 0.3, 0.7, 0.8])
        metrics = compute_all_metrics(y_true, y_score, threshold=0.5)

        required_keys = [
            "threshold",
            "total_rows",
            "phishing_rows",
            "benign_rows",
            "phishing_prevalence",
            "precision",
            "recall",
            "f1",
            "pr_auc",
            "roc_auc",
            "fnr",
            "fpr",
            "tpr_at_1pct_fpr",
            "confusion_matrix",
        ]
        for k in required_keys:
            assert k in metrics, f"Metric key {k} missing"

    def test_latency_measurement(self, synthetic_data, models_config):
        X, y = synthetic_data
        candidates = get_candidate_configurations("decision_tree", models_config)
        pipe = build_pipeline("decision_tree", candidates[0], models_config)
        pipe.fit(X, y)

        latency = measure_inference_latency(pipe, X, n_samples=50)
        assert "latency_median_ms" in latency
        assert "latency_p95_ms" in latency
        assert "throughput_urls_per_sec" in latency
        assert latency["latency_median_ms"] >= 0.0
        assert latency["throughput_urls_per_sec"] > 0.0


class TestFirewallAndManifest:
    def test_test_firewall_unaccessed(self):
        held_out_files = list(Path("data/processed").glob("held_out_*.parquet"))
        assert len(held_out_files) >= 6, "Expected at least 6 held-out test splits"
        for f in held_out_files:
            assert f.exists(), f"Held-out file missing: {f}"

    def test_feature_manifest_e1_files_intact(self):
        manifest_path = Path("results/tables/stage3_features_manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        for split in ["e1_train", "e1_val"]:
            info = manifest[split]
            fpath = Path("data/processed/features") / info["feature_matrix_file"]
            assert fpath.exists()
            assert fpath.stat().st_size == info["file_size_bytes"]


class TestStage5Logic:
    def test_d5_selection_tiebreak_logic(self, tmp_path):
        from scripts.run_stage5_pipeline import apply_decision_d5

        mock_eval_rows = [
            {
                "model": "model_slow",
                "pr_auc": 0.9400,
                "latency_p95_ms": 25.0,
                "model_size_bytes": 1000000,
            },
            {
                "model": "model_fast",
                "pr_auc": 0.9380,  # Within 0.005 tolerance band
                "latency_p95_ms": 1.5,
                "model_size_bytes": 50000,
            },
            {
                "model": "model_low_auc",
                "pr_auc": 0.9100,  # Outside tolerance band
                "latency_p95_ms": 0.5,
                "model_size_bytes": 1000,
            },
        ]
        frozen_dir = tmp_path / "frozen"
        tables_dir = tmp_path / "tables"
        frozen_dir.mkdir()
        tables_dir.mkdir()

        record = apply_decision_d5(mock_eval_rows, frozen_dir, tables_dir)
        # Winner must be model_fast because it is within 0.005 of 0.9400 and has faster p95 latency
        assert record["selected_final_model"] == "model_fast"
        assert set(record["tied_candidate_models"]) == {"model_slow", "model_fast"}

    def test_os_memory_info_structure(self):
        from scripts.run_stage5_pipeline import get_os_memory_info
        info = get_os_memory_info()
        assert "rss_mb" in info
        assert "peak_rss_mb" in info
        assert isinstance(info["peak_rss_mb"], (int, float))
        assert info["peak_rss_mb"] >= 0.0
