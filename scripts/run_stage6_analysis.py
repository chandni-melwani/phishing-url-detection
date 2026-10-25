"""
run_stage6_analysis.py
======================
Orchestrates the Stage 6 analysis pipeline per AGENTS.md §6 and §10:
1. Degradation Table: model x (E1, E2, E3a, E3b) with absolute and relative degradation.
2. Monthly Temporal Decay Curves: evaluated on top-3 supervised models (RF, XGBoost, DT).
3. Feature Stability: permutation importance, top-k Jaccard overlap, Spearman rank correlation.
4. Distribution Drift: PSI and KS statistics between train and test sets across settings.
5. Error Analysis: qualitative analysis and pattern extraction for missed phishing and false alarms.
6. Computational Efficiency: consolidated latency, throughput, model size, and training time.

All analyses use saved models and cached feature matrices. No re-training or threshold changes.
Memory usage is monitored to guarantee adherence to the 4 GB RAM budget.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.drift import drift_report, psi, ks_statistic
from src.evaluate_models import compute_all_metrics, get_prediction_scores
from src.feature_stability import permutation_importance, spearman_rank_correlation, top_k_overlap


def get_os_memory_info() -> dict[str, float]:
    """Query current and peak process memory from Windows OS via PSAPI."""
    try:
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        success = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if success:
            mb = 1024 * 1024
            return {
                "rss_mb": round(counters.WorkingSetSize / mb, 2),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / mb, 2),
                "private_commit_mb": round(counters.PrivateUsage / mb, 2),
            }
    except Exception:
        pass
    return {"rss_mb": -1.0, "peak_rss_mb": -1.0, "private_commit_mb": -1.0}


# =====================================================================
# 1. DEGRADATION ANALYSIS
# =====================================================================
def run_degradation_analysis(
    stage5_metrics_csv: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Compute headline metric degradation from internal baseline to shifted settings."""
    print("\n--- Running 1. Degradation Analysis ---")
    df = pd.read_csv(stage5_metrics_csv)

    settings_order = [
        "e1_internal_test",
        "e2_temporal_test",
        "e3a_cross_source_primary",
        "e3a_cross_source_sensitivity",
        "e3b_cross_source_primary",
        "e3b_cross_source_sensitivity",
    ]
    headline_metrics = ["roc_auc", "tpr_at_1pct_fpr", "pr_auc", "f1", "precision", "recall", "fpr", "fnr"]

    e1_baseline = df[df["setting"] == "e1_internal_test"].set_index("model")

    records = []
    for _, row in df.iterrows():
        model = row["model"]
        setting = row["setting"]
        base_row = e1_baseline.loc[model]

        rec: dict[str, Any] = {
            "model": model,
            "setting": setting,
            "phishing_prevalence": row["phishing_prevalence"],
            "total_rows": row["total_rows"],
        }

        for m in headline_metrics:
            val = float(row[m])
            base_val = float(base_row[m])
            delta_abs = round(base_val - val, 4)
            delta_rel = round((delta_abs / base_val * 100.0), 2) if base_val != 0 else 0.0

            rec[f"{m}"] = val
            rec[f"{m}_delta_abs"] = delta_abs
            rec[f"{m}_delta_rel_pct"] = delta_rel

        records.append(rec)

    deg_df = pd.DataFrame(records)
    out_file = output_dir / "stage6_degradation_matrix.csv"
    deg_df.to_csv(out_file, index=False)
    print(f"Saved degradation matrix to {out_file}")

    # Create headline pivot table (ROC-AUC and TPR@1%FPR)
    summary_pivots = []
    for metric in ["roc_auc", "tpr_at_1pct_fpr", "pr_auc", "f1"]:
        pivot = df.pivot(index="model", columns="setting", values=metric)
        pivot["metric"] = metric
        summary_pivots.append(pivot)

    summary_df = pd.concat(summary_pivots).reset_index()
    summary_out = output_dir / "stage6_degradation_summary.csv"
    summary_df.to_csv(summary_out, index=False)
    print(f"Saved degradation summary pivot to {summary_out}")

    return deg_df


# =====================================================================
# 2. MONTHLY TEMPORAL DECAY CURVES
# =====================================================================
def run_monthly_decay_analysis(
    e2_test_metadata_path: Path,
    e2_test_features_path: Path,
    models_dir: Path,
    e2_thresholds_path: Path,
    output_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Evaluate top 3 supervised models by validation score on E2 monthly windows."""
    print("\n--- Running 2. Monthly Temporal Decay Analysis ---")
    # Top 3 models by validation score selected prior to test evaluation:
    # 1. Random Forest (0.8615), 2. XGBoost (0.8577), 3. Decision Tree (0.8169)
    top_models = ["random_forest", "xgboost", "decision_tree"]

    with open(e2_thresholds_path, "r", encoding="utf-8") as f:
        thresholds_data = json.load(f)

    meta_df = pd.read_parquet(e2_test_metadata_path, columns=["year_month", "label"])
    feat_df = pd.read_parquet(e2_test_features_path)
    feature_cols = [c for c in feat_df.columns if c not in ("label", "registered_domain")]
    X_all = feat_df[feature_cols]
    y_all = meta_df["label"].to_numpy()

    months = sorted(meta_df["year_month"].unique())
    print(f"Temporal windows: {months}")

    decay_records = []
    for model_name in top_models:
        model_path = models_dir / f"e2_{model_name}.joblib"
        print(f"Loading {model_path} for temporal slicing...")
        pipeline = joblib.load(model_path)
        thresh = float(thresholds_data[model_name]["threshold"])

        for m in months:
            mask = (meta_df["year_month"] == m).to_numpy()
            X_m = X_all.iloc[mask]
            y_m = y_all[mask]

            scores_m = get_prediction_scores(pipeline, X_m)
            metrics_m = compute_all_metrics(y_m, scores_m, threshold=thresh)

            decay_records.append({
                "model": model_name,
                "year_month": m,
                "threshold": thresh,
                "total_rows": metrics_m["total_rows"],
                "phishing_rows": metrics_m["phishing_rows"],
                "benign_rows": metrics_m["benign_rows"],
                "phishing_prevalence": metrics_m["phishing_prevalence"],
                "pr_auc": metrics_m["pr_auc"],
                "roc_auc": metrics_m["roc_auc"],
                "f1": metrics_m["f1"],
                "precision": metrics_m["precision"],
                "recall": metrics_m["recall"],
                "fpr": metrics_m["fpr"],
                "fnr": metrics_m["fnr"],
                "tpr_at_1pct_fpr": metrics_m["tpr_at_1pct_fpr"],
            })

    decay_df = pd.DataFrame(decay_records)
    decay_out = output_dir / "stage6_monthly_decay.csv"
    decay_df.to_csv(decay_out, index=False)
    print(f"Saved monthly decay metrics to {decay_out}")

    # Generate Plotly interactive figure
    fig = go.Figure()
    colors = {"xgboost": "#1f77b4", "random_forest": "#2ca02c", "decision_tree": "#ff7f0e"}

    for model_name in top_models:
        sub = decay_df[decay_df["model"] == model_name]
        fig.add_trace(go.Scatter(
            x=sub["year_month"],
            y=sub["f1"],
            mode="lines+markers",
            name=f"{model_name.replace('_', ' ').title()} F1",
            line=dict(color=colors.get(model_name, "#333"), width=2),
        ))
        fig.add_trace(go.Scatter(
            x=sub["year_month"],
            y=sub["roc_auc"],
            mode="lines+markers",
            name=f"{model_name.replace('_', ' ').title()} ROC-AUC",
            line=dict(color=colors.get(model_name, "#333"), width=2, dash="dash"),
        ))

    # Add prevalence on secondary view or baseline
    sub_prev = decay_df[decay_df["model"] == "xgboost"]
    fig.add_trace(go.Scatter(
        x=sub_prev["year_month"],
        y=sub_prev["phishing_prevalence"],
        mode="lines+markers",
        name="Phishing Prevalence",
        line=dict(color="#d62728", width=1.5, dash="dot"),
    ))

    fig.update_layout(
        title="Monthly Performance Decay on E2 Temporal Test Split (2025-09 to 2025-12)",
        xaxis_title="Month",
        yaxis_title="Score",
        yaxis=dict(range=[0.0, 1.05]),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
    )

    fig_html = figures_dir / "monthly_decay_curves.html"
    fig_json = figures_dir / "monthly_decay_curves.json"
    fig.write_html(str(fig_html))
    with open(fig_json, "w", encoding="utf-8") as f:
        f.write(fig.to_json())
    print(f"Saved monthly decay figure to {fig_html}")

    return decay_df


# =====================================================================
# 3. FEATURE STABILITY ANALYSIS
# =====================================================================
def run_feature_stability_analysis(
    features_dir: Path,
    models_dir: Path,
    output_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Compute permutation importance, top-k Jaccard overlap, and Spearman rank correlation."""
    print("\n--- Running 3. Feature Stability Analysis ---")
    settings = {
        "e1_internal": {
            "model_path": models_dir / "e1_xgboost.joblib",
            "features_path": features_dir / "e1_val_features.parquet",
        },
        "e2_temporal": {
            "model_path": models_dir / "e2_xgboost.joblib",
            "features_path": features_dir / "e2_val_features.parquet",
        },
        "e3b_cross_source": {
            "model_path": models_dir / "e3b_xgboost.joblib",
            "features_path": features_dir / "b_dev_val_features.parquet",
        },
    }

    importance_dfs: dict[str, pd.DataFrame] = {}
    for s_name, cfg in settings.items():
        print(f"Computing permutation importance for setting: {s_name}...")
        pipeline = joblib.load(cfg["model_path"])
        df_feat = pd.read_parquet(cfg["features_path"])
        X = df_feat[[c for c in df_feat.columns if c not in ("label", "registered_domain")]]
        y = df_feat["label"].to_numpy()

        imp_df = permutation_importance(
            pipeline=pipeline,
            X=X,
            y=y,
            n_repeats=5,
            random_seed=42,
            split_name=s_name,
            output_dir=output_dir,
            max_eval_samples=20000,
        )
        importance_dfs[s_name] = imp_df

    # Combine rankings into single table
    all_ranks_df = pd.DataFrame({"feature": importance_dfs["e1_internal"]["feature"]})
    for s_name, df in importance_dfs.items():
        rank_map = df.set_index("feature")["rank"]
        score_map = df.set_index("feature")["mean_importance"]
        all_ranks_df[f"{s_name}_rank"] = all_ranks_df["feature"].map(rank_map)
        all_ranks_df[f"{s_name}_mean_importance"] = all_ranks_df["feature"].map(score_map)

    ranks_out = output_dir / "stage6_feature_stability_ranks.csv"
    all_ranks_df.to_csv(ranks_out, index=False)
    print(f"Saved feature stability ranks to {ranks_out}")

    # Top-k overlaps
    jaccard_top5 = top_k_overlap(importance_dfs, k=5)
    jaccard_top10 = top_k_overlap(importance_dfs, k=10)
    spearman_corr = spearman_rank_correlation(importance_dfs)

    stability_report = {
        "jaccard_top5": jaccard_top5.to_dict(),
        "jaccard_top10": jaccard_top10.to_dict(),
        "spearman_rank_correlation": spearman_corr.to_dict(),
        "top5_features_by_setting": {
            s: df.head(5)["feature"].tolist() for s, df in importance_dfs.items()
        },
        "top10_features_by_setting": {
            s: df.head(10)["feature"].tolist() for s, df in importance_dfs.items()
        },
    }

    stab_json_out = output_dir / "stage6_feature_stability.json"
    with open(stab_json_out, "w", encoding="utf-8") as f:
        json.dump(stability_report, f, indent=2)
    print(f"Saved feature stability metrics to {stab_json_out}")

    # Plotly Bar chart for top features in E1 vs E2 vs E3b
    top_features_union = list(dict.fromkeys(
        importance_dfs["e1_internal"].head(8)["feature"].tolist() +
        importance_dfs["e2_temporal"].head(8)["feature"].tolist() +
        importance_dfs["e3b_cross_source"].head(8)["feature"].tolist()
    ))

    fig = go.Figure()
    for s_name in settings.keys():
        sub_imp = importance_dfs[s_name].set_index("feature")
        scores = [sub_imp.loc[f, "mean_importance"] if f in sub_imp.index else 0.0 for f in top_features_union]
        fig.add_trace(go.Bar(
            name=s_name,
            x=top_features_union,
            y=scores,
        ))

    fig.update_layout(
        title="Feature Permutation Importance (PR-AUC Drop) Across Validation Settings (XGBoost)",
        xaxis_title="Feature",
        yaxis_title="Mean PR-AUC Drop",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5),
    )
    fig_html = figures_dir / "feature_stability_rankings.html"
    fig_json = figures_dir / "feature_stability_rankings.json"
    fig.write_html(str(fig_html))
    with open(fig_json, "w", encoding="utf-8") as f:
        f.write(fig.to_json())
    print(f"Saved feature stability figure to {fig_html}")

    return stability_report


# =====================================================================
# 4. DISTRIBUTION DRIFT ANALYSIS (PSI & KS)
# =====================================================================
def run_distribution_drift_analysis(
    features_dir: Path,
    output_dir: Path,
    figures_dir: Path,
) -> pd.DataFrame:
    """Compute PSI and KS statistics for temporal and cross-source feature distributions."""
    print("\n--- Running 4. Distribution Drift Analysis ---")

    pairs = [
        {
            "name": "temporal_e2_train_vs_e2_test",
            "train_path": features_dir / "e2_train_features.parquet",
            "test_path": features_dir / "held_out_e2_test_features.parquet",
        },
        {
            "name": "cross_source_a_to_b",
            "train_path": features_dir / "e2_train_features.parquet",
            "test_path": features_dir / "held_out_e3a_test_primary_features.parquet",
        },
        {
            "name": "cross_source_b_to_a",
            "train_path": features_dir / "b_dev_train_features.parquet",
            "test_path": features_dir / "held_out_e3b_test_primary_features.parquet",
        },
    ]

    all_drift_dfs = []
    for pair in pairs:
        print(f"Calculating drift for {pair['name']}...")
        df_train = pd.read_parquet(pair["train_path"])
        df_test = pd.read_parquet(pair["test_path"])

        feature_cols = [c for c in df_train.columns if c not in ("label", "registered_domain")]
        report_df = drift_report(
            X_train=df_train,
            X_test=df_test,
            feature_names=feature_cols,
            split_name=pair["name"],
            output_dir=output_dir,
        )
        all_drift_dfs.append(report_df)

    combined_drift = pd.concat(all_drift_dfs, ignore_index=True)
    combined_out = output_dir / "stage6_drift_psi_ks.csv"
    combined_drift.to_csv(combined_out, index=False)
    print(f"Saved combined drift report to {combined_out}")

    # Summary of severe drift features per setting
    severe_summary = {}
    for pair in pairs:
        p_name = pair["name"]
        sub = combined_drift[combined_drift["split_name"] == p_name]
        severe = sub[sub["drift_level"] == "severe"][["feature", "psi", "ks_statistic"]].to_dict(orient="records")
        moderate = sub[sub["drift_level"] == "moderate"][["feature", "psi", "ks_statistic"]].to_dict(orient="records")
        severe_summary[p_name] = {
            "severe_drift_count": len(severe),
            "moderate_drift_count": len(moderate),
            "severe_features": severe,
            "moderate_features": moderate,
        }

    summary_out = output_dir / "stage6_drift_summary.json"
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(severe_summary, f, indent=2)
    print(f"Saved drift summary to {summary_out}")

    # Plotly figure of PSI values
    top_drift_features = combined_drift.groupby("feature")["psi"].max().sort_values(ascending=False).head(15).index.tolist()
    fig = go.Figure()

    for pair in pairs:
        p_name = pair["name"]
        sub = combined_drift[combined_drift["split_name"] == p_name].set_index("feature")
        psi_vals = [sub.loc[f, "psi"] if f in sub.index else 0.0 for f in top_drift_features]
        fig.add_trace(go.Bar(
            name=p_name.replace("_", " ").title(),
            x=top_drift_features,
            y=psi_vals,
        ))

    # Add threshold lines
    fig.add_hline(y=0.10, line_dash="dot", line_color="orange", annotation_text="Moderate Shift (0.10)")
    fig.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Severe Shift (0.25)")

    fig.update_layout(
        title="Top Feature Distribution Drift (Population Stability Index - PSI) Across Settings",
        xaxis_title="Feature",
        yaxis_title="PSI",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.5, xanchor="center", x=0.5),
    )

    fig_html = figures_dir / "feature_drift_summary.html"
    fig_json = figures_dir / "feature_drift_summary.json"
    fig.write_html(str(fig_html))
    with open(fig_json, "w", encoding="utf-8") as f:
        f.write(fig.to_json())
    print(f"Saved drift figure to {fig_html}")

    return combined_drift


# =====================================================================
# 5. QUALITATIVE ERROR ANALYSIS
# =====================================================================
def run_error_analysis(
    features_dir: Path,
    processed_dir: Path,
    models_dir: Path,
    frozen_dir: Path,
    output_dir: Path,
    n_samples: int = 50,
) -> dict[str, Any]:
    """Perform error analysis on false positives and false negatives for final XGBoost model."""
    print("\n--- Running 5. Error Analysis ---")

    # Load final XGBoost models and thresholds
    with open(frozen_dir / "stage5_e2_thresholds.json", "r", encoding="utf-8") as f:
        e2_thresh = float(json.load(f)["xgboost"]["threshold"])
    with open(frozen_dir / "stage5_e3b_thresholds.json", "r", encoding="utf-8") as f:
        e3b_thresh = float(json.load(f)["xgboost"]["threshold"])

    e2_xgb = joblib.load(models_dir / "e2_xgboost.joblib")
    e3b_xgb = joblib.load(models_dir / "e3b_xgboost.joblib")

    eval_scenarios = [
        {
            "setting": "e2_temporal",
            "model": e2_xgb,
            "threshold": e2_thresh,
            "meta_path": processed_dir / "held_out_e2_test.parquet",
            "feat_path": features_dir / "held_out_e2_test_features.parquet",
        },
        {
            "setting": "e3a_cross_source_primary",
            "model": e2_xgb,
            "threshold": e2_thresh,
            "meta_path": processed_dir / "held_out_e3a_test_primary.parquet",
            "feat_path": features_dir / "held_out_e3a_test_primary_features.parquet",
        },
        {
            "setting": "e3b_cross_source_primary",
            "model": e3b_xgb,
            "threshold": e3b_thresh,
            "meta_path": processed_dir / "held_out_e3b_test_primary.parquet",
            "feat_path": features_dir / "held_out_e3b_test_primary_features.parquet",
        },
    ]

    error_analysis_data: dict[str, Any] = {}
    rng = np.random.default_rng(42)

    for sc in eval_scenarios:
        s_name = sc["setting"]
        print(f"Extracting error profiles for {s_name}...")

        meta_df = pd.read_parquet(sc["meta_path"], columns=["url_raw", "label"])
        feat_df = pd.read_parquet(sc["feat_path"])
        feature_cols = [c for c in feat_df.columns if c not in ("label", "registered_domain")]

        scores = get_prediction_scores(sc["model"], feat_df[feature_cols])
        preds = (scores >= sc["threshold"]).astype(int)
        y = meta_df["label"].to_numpy()

        fp_indices = np.where((y == 0) & (preds == 1))[0]
        fn_indices = np.where((y == 1) & (preds == 0))[0]
        tp_indices = np.where((y == 1) & (preds == 1))[0]
        tn_indices = np.where((y == 0) & (preds == 0))[0]

        # Calculate mean feature profile for each quadrant (numeric only)
        profiles = {
            "TP_mean": feat_df.iloc[tp_indices][feature_cols].mean(numeric_only=True).round(4).to_dict() if len(tp_indices) > 0 else {},
            "TN_mean": feat_df.iloc[tn_indices][feature_cols].mean(numeric_only=True).round(4).to_dict() if len(tn_indices) > 0 else {},
            "FP_mean": feat_df.iloc[fp_indices][feature_cols].mean(numeric_only=True).round(4).to_dict() if len(fp_indices) > 0 else {},
            "FN_mean": feat_df.iloc[fn_indices][feature_cols].mean(numeric_only=True).round(4).to_dict() if len(fn_indices) > 0 else {},
        }

        # Safe sample extraction (anonymized structural representations)
        sample_fp = []
        if len(fp_indices) > 0:
            chosen_fp = rng.choice(fp_indices, size=min(n_samples, len(fp_indices)), replace=False)
            for idx in chosen_fp:
                sample_fp.append({
                    "url_string": str(meta_df.iloc[idx]["url_raw"]),
                    "score": round(float(scores[idx]), 4),
                    "url_length": int(feat_df.iloc[idx]["url_length"]),
                    "host_entropy": round(float(feat_df.iloc[idx]["host_entropy"]), 4),
                    "hyphen_count_host": int(feat_df.iloc[idx]["hyphen_count_host"]),
                    "suspicious_keyword_count": int(feat_df.iloc[idx]["suspicious_keyword_count"]),
                })

        sample_fn = []
        if len(fn_indices) > 0:
            chosen_fn = rng.choice(fn_indices, size=min(n_samples, len(fn_indices)), replace=False)
            for idx in chosen_fn:
                sample_fn.append({
                    "url_string": str(meta_df.iloc[idx]["url_raw"]),
                    "score": round(float(scores[idx]), 4),
                    "url_length": int(feat_df.iloc[idx]["url_length"]),
                    "host_entropy": round(float(feat_df.iloc[idx]["host_entropy"]), 4),
                    "hyphen_count_host": int(feat_df.iloc[idx]["hyphen_count_host"]),
                    "suspicious_keyword_count": int(feat_df.iloc[idx]["suspicious_keyword_count"]),
                })

        error_analysis_data[s_name] = {
            "total_evaluated": len(y),
            "tp_count": int(len(tp_indices)),
            "tn_count": int(len(tn_indices)),
            "fp_count": int(len(fp_indices)),
            "fn_count": int(len(fn_indices)),
            "feature_profiles": profiles,
            "sample_false_positives": sample_fp[:10],  # preview 10 in json
            "sample_false_negatives": sample_fn[:10],
        }

    err_out = output_dir / "stage6_error_analysis.json"
    with open(err_out, "w", encoding="utf-8") as f:
        json.dump(error_analysis_data, f, indent=2)
    print(f"Saved error analysis summary to {err_out}")

    return error_analysis_data


# =====================================================================
# 6. COMPUTATIONAL EFFICIENCY SUMMARY
# =====================================================================
def run_efficiency_summary(
    stage4_val_csv: Path,
    stage5_e2_val_csv: Path,
    stage5_e3b_val_csv: Path,
    stage5_test_csv: Path,
    models_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Consolidate computational efficiency, model size, and inference latency."""
    print("\n--- Running 6. Efficiency Summary ---")
    df_e1 = pd.read_csv(stage4_val_csv)
    df_e2 = pd.read_csv(stage5_e2_val_csv)
    df_e3b = pd.read_csv(stage5_e3b_val_csv)

    models = df_e1["model"].unique().tolist()
    records = []

    for m in models:
        row_e1 = df_e1[df_e1["model"] == m].iloc[0]
        row_e2 = df_e2[df_e2["model"] == m].iloc[0]
        row_e3b = df_e3b[df_e3b["model"] == m].iloc[0]

        # File sizes
        size_e1 = (models_dir / f"e1_{m}.joblib").stat().st_size if (models_dir / f"e1_{m}.joblib").exists() else 0
        size_e2 = (models_dir / f"e2_{m}.joblib").stat().st_size if (models_dir / f"e2_{m}.joblib").exists() else 0
        size_e3b = (models_dir / f"e3b_{m}.joblib").stat().st_size if (models_dir / f"e3b_{m}.joblib").exists() else 0

        records.append({
            "model": m,
            "e1_train_time_s": row_e1["train_time_s"],
            "e2_train_time_s": row_e2["train_time_s"],
            "e3b_train_time_s": row_e3b["train_time_s"],
            "e2_latency_median_ms": row_e2["latency_median_ms"],
            "e2_latency_p95_ms": row_e2["latency_p95_ms"],
            "e2_throughput_urls_per_sec": row_e2["throughput_urls_per_sec"],
            "e1_model_size_bytes": size_e1,
            "e2_model_size_bytes": size_e2,
            "e3b_model_size_bytes": size_e3b,
            "e2_model_size_mb": round(size_e2 / (1024 * 1024), 2),
        })

    eff_df = pd.DataFrame(records)
    out_file = output_dir / "stage6_efficiency_summary.csv"
    eff_df.to_csv(out_file, index=False)
    print(f"Saved efficiency summary to {out_file}")

    return eff_df


# =====================================================================
# MAIN ORCHESTRATOR
# =====================================================================
def main() -> None:
    t_start = time.time()
    print("=" * 70)
    print("STAGE 6 ANALYSIS PIPELINE: GENERALIZATION, STABILITY & DRIFT")
    print("=" * 70)

    tables_dir = Path("results/tables")
    figures_dir = Path("results/figures")
    frozen_dir = Path("results/frozen")
    models_dir = Path("models")
    features_dir = Path("data/processed/features")
    processed_dir = Path("data/processed")

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Degradation Analysis
    run_degradation_analysis(
        stage5_metrics_csv=tables_dir / "stage5_all_test_metrics.csv",
        output_dir=tables_dir,
    )

    # 2. Monthly Decay Analysis
    run_monthly_decay_analysis(
        e2_test_metadata_path=processed_dir / "held_out_e2_test.parquet",
        e2_test_features_path=features_dir / "held_out_e2_test_features.parquet",
        models_dir=models_dir,
        e2_thresholds_path=frozen_dir / "stage5_e2_thresholds.json",
        output_dir=tables_dir,
        figures_dir=figures_dir,
    )

    # 3. Feature Stability Analysis
    run_feature_stability_analysis(
        features_dir=features_dir,
        models_dir=models_dir,
        output_dir=tables_dir,
        figures_dir=figures_dir,
    )

    # 4. Distribution Drift Analysis
    run_distribution_drift_analysis(
        features_dir=features_dir,
        output_dir=tables_dir,
        figures_dir=figures_dir,
    )

    # 5. Qualitative Error Analysis
    run_error_analysis(
        features_dir=features_dir,
        processed_dir=processed_dir,
        models_dir=models_dir,
        frozen_dir=frozen_dir,
        output_dir=tables_dir,
        n_samples=50,
    )

    # 6. Computational Efficiency Summary
    run_efficiency_summary(
        stage4_val_csv=tables_dir / "stage4_e1_validation_metrics.csv",
        stage5_e2_val_csv=tables_dir / "stage5_e2_validation_metrics.csv",
        stage5_e3b_val_csv=tables_dir / "stage5_e3b_validation_metrics.csv",
        stage5_test_csv=tables_dir / "stage5_all_test_metrics.csv",
        models_dir=models_dir,
        output_dir=tables_dir,
    )

    # Resource summary
    elapsed = round(time.time() - t_start, 2)
    mem_info = get_os_memory_info()
    exec_summary = {
        "stage": 6,
        "status": "COMPLETED",
        "total_elapsed_seconds": elapsed,
        "os_memory_info": mem_info,
    }
    with open(tables_dir / "stage6_execution_summary.json", "w", encoding="utf-8") as f:
        json.dump(exec_summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"STAGE 6 ANALYSIS COMPLETED in {elapsed}s | Peak RSS: {mem_info.get('peak_rss_mb')} MB")
    print("=" * 70)


if __name__ == "__main__":
    main()
