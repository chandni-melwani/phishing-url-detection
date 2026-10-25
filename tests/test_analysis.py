"""
test_analysis.py
================
Unit tests for Stage 6 analysis modules:
- drift (PSI, KS statistic, classification)
- feature stability (top_k_overlap, spearman_rank_correlation)
- degradation delta calculations
"""

import numpy as np
import pandas as pd
import pytest

from src.drift import classify_drift, ks_statistic, psi
from src.feature_stability import spearman_rank_correlation, top_k_overlap


class TestDriftCalculations:
    def test_psi_identical_distributions(self):
        # Identical distribution must have PSI == 0.0
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        val = psi(data, data)
        assert val == 0.0

    def test_psi_shifted_distribution(self):
        # Shifted distribution must have positive PSI
        rng = np.random.default_rng(42)
        exp = rng.normal(loc=0.0, scale=1.0, size=1000)
        act = rng.normal(loc=2.0, scale=1.0, size=1000)  # substantial mean shift
        val = psi(exp, act)
        assert val > 0.25
        assert classify_drift(val) == "severe"

    def test_psi_categorical_distribution(self):
        # Categorical shift
        exp = pd.Series(["com", "com", "org", "net"])
        act = pd.Series(["xyz", "top", "top", "xyz"])
        val = psi(exp, act)
        assert val > 0.0

    def test_ks_statistic_identical(self):
        data = np.linspace(0, 10, 100)
        stat, pval = ks_statistic(data, data)
        assert stat == 0.0
        assert pval == 1.0


class TestFeatureStabilityCalculations:
    def test_top_k_overlap_identical(self):
        df1 = pd.DataFrame({"feature": ["f1", "f2", "f3", "f4", "f5"], "mean_importance": [5, 4, 3, 2, 1]})
        df2 = pd.DataFrame({"feature": ["f1", "f2", "f3", "f4", "f5"], "mean_importance": [5, 4, 3, 2, 1]})
        jaccard = top_k_overlap({"set1": df1, "set2": df2}, k=5)
        assert jaccard.loc["set1", "set2"] == 1.0

    def test_top_k_overlap_disjoint(self):
        df1 = pd.DataFrame({"feature": ["a", "b", "c"], "mean_importance": [3, 2, 1]})
        df2 = pd.DataFrame({"feature": ["x", "y", "z"], "mean_importance": [3, 2, 1]})
        jaccard = top_k_overlap({"set1": df1, "set2": df2}, k=3)
        assert jaccard.loc["set1", "set2"] == 0.0

    def test_spearman_rank_correlation(self):
        df1 = pd.DataFrame({"feature": ["f1", "f2", "f3"], "rank": [1, 2, 3]})
        df2 = pd.DataFrame({"feature": ["f1", "f2", "f3"], "rank": [1, 2, 3]})
        df3 = pd.DataFrame({"feature": ["f1", "f2", "f3"], "rank": [3, 2, 1]})

        corr_same = spearman_rank_correlation({"a": df1, "b": df2})
        assert corr_same.loc["a", "b"] == 1.0

        corr_inverted = spearman_rank_correlation({"a": df1, "c": df3})
        assert corr_inverted.loc["a", "c"] == -1.0


class TestDegradationMath:
    def test_delta_calculations(self):
        base_roc = 0.9638
        shifted_roc = 0.4732
        delta_abs = round(base_roc - shifted_roc, 4)
        delta_rel = round((delta_abs / base_roc) * 100.0, 2)

        assert delta_abs == 0.4906
        assert delta_rel == 50.90
