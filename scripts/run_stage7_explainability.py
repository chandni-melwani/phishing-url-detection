"""
run_stage7_explainability.py
============================
Orchestrates Stage 7: Final Model & Explainability Pipeline per AGENTS.md §7, §8, §10:
1. Loads the frozen D5-selected final XGBoost model (models/e2_xgboost.joblib).
2. Generates the 300-row reproducible background sample from e2_train (seed 42),
   preprocesses it, and saves it to models/shap_background.parquet.
3. Builds the SHAP TreeExplainer in raw margin space, verifying exact additivity.
4. Computes global feature importance across 2,000 validation samples from e2_val,
   aggregating one-hot TLD categories back to the 28 raw feature names.
5. Generates local explanation test cases (high-confidence phishing, legitimate, borderline,
   false positive, and false negative) exclusively from authorized validation data (e2_val).
6. Exports tables, Plotly figures, and structured JSON test cases.
"""

from __future__ import annotations

import json
import os
import sys
import time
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
import yaml

from src.explain import (
    DISCLAIMER_TEXT,
    aggregate_feature_contributions,
    build_raw_to_transformed_mapping,
    build_shap_explainer,
    explain_prediction,
    load_feature_config,
)


def run_stage7_pipeline() -> dict[str, Any]:
    t0 = time.time()
    print("=" * 70)
    print("STAGE 7: FINAL MODEL & EXPLAINABILITY PIPELINE")
    print("=" * 70)

    models_dir = Path("models")
    tables_dir = Path("results/tables")
    figures_dir = Path("results/figures")
    frozen_dir = Path("results/frozen")
    features_dir = Path("data/processed/features")
    processed_dir = Path("data/processed")

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen final model and threshold
    model_path = models_dir / "e2_xgboost.joblib"
    threshold_path = frozen_dir / "stage5_e2_thresholds.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Final model not found at: {model_path}")

    print(f"Loading frozen final model: {model_path}...")
    pipeline = joblib.load(model_path)

    with open(threshold_path, "r", encoding="utf-8") as f:
        frozen_thresh_data = json.load(f)
    frozen_threshold = float(frozen_thresh_data["xgboost"]["threshold"])
    print(f"Frozen decision threshold: {frozen_threshold:.6f}")

    feature_config = load_feature_config()

    # 2. Build 300-row reproducible background sample from e2_train
    print("\n--- Generating 300-row Background Sample from e2_train ---")
    e2_train_feat_path = features_dir / "e2_train_features.parquet"
    df_e2_train = pd.read_parquet(e2_train_feat_path)

    # Exclude labels and metadata
    raw_feature_cols = [c for c in df_e2_train.columns if c not in ("label", "registered_domain")]
    print(f"Derived raw feature count: {len(raw_feature_cols)} features")

    # Sample 300 rows with fixed seed 42
    bg_sample = df_e2_train[raw_feature_cols].sample(n=300, random_state=42).reset_index(drop=True)
    bg_out_model = models_dir / "shap_background.parquet"
    bg_out_table = tables_dir / "shap_background_sample.parquet"
    bg_sample.to_parquet(bg_out_model, index=False)
    bg_sample.to_parquet(bg_out_table, index=False)
    print(f"Saved background sample to {bg_out_model} and {bg_out_table} ({len(bg_sample)} rows)")

    # 3. Build SHAP TreeExplainer
    print("\n--- Initializing SHAP TreeExplainer ---")
    explainer, raw_feature_names, raw_to_trans_indices = build_shap_explainer(pipeline, bg_sample)
    base_value = float(explainer.expected_value)
    print(f"Explainer base value (expected margin): {base_value:.4f}")
    print(f"Transformed space features count: {len(explainer.data[0])} columns")

    # 4. Global Feature Importance across 2,000 validation samples from e2_val
    print("\n--- Computing Global SHAP Importance across 2,000 e2_val samples ---")
    e2_val_feat_path = features_dir / "e2_val_features.parquet"
    df_e2_val = pd.read_parquet(e2_val_feat_path)

    val_eval_sample = df_e2_val[raw_feature_cols].sample(n=2000, random_state=42).reset_index(drop=True)
    preprocessor = pipeline.named_steps["preprocessor"]
    Xt_val = preprocessor.transform(val_eval_sample)

    print("Computing SHAP values on 2,000 samples...")
    t_shap_start = time.time()
    shap_val_raw = explainer(Xt_val)
    t_shap_elapsed = time.time() - t_shap_start
    print(f"SHAP computation completed in {t_shap_elapsed:.2f}s")

    # Check additivity across all 2,000 samples
    classifier = pipeline.named_steps["classifier"]
    raw_margins = classifier.predict(Xt_val, output_margin=True)
    sums_shap = np.sum(shap_val_raw.values, axis=1) + base_value
    max_additivity_err = float(np.max(np.abs(sums_shap - raw_margins)))
    print(f"Maximum SHAP additivity error on 2,000 samples: {max_additivity_err:.2e}")
    assert max_additivity_err < 1e-4, f"Additivity error {max_additivity_err} exceeded tolerance"

    # Aggregate one-hot columns back to 28 raw features
    aggregated_matrix = np.zeros((len(val_eval_sample), len(raw_feature_names)), dtype=float)
    for j, feat in enumerate(raw_feature_names):
        indices = raw_to_trans_indices[feat]
        aggregated_matrix[:, j] = np.sum(shap_val_raw.values[:, indices], axis=1)

    # Verify additivity after raw feature aggregation
    agg_sums = np.sum(aggregated_matrix, axis=1) + base_value
    max_agg_err = float(np.max(np.abs(agg_sums - raw_margins)))
    print(f"Maximum additivity error after aggregation to 28 features: {max_agg_err:.2e}")
    assert max_agg_err < 1e-4, f"Aggregated additivity error {max_agg_err} exceeded tolerance"

    # Global importance = mean absolute SHAP value
    mean_abs_shap = np.mean(np.abs(aggregated_matrix), axis=0)
    global_imp_df = pd.DataFrame({
        "feature": raw_feature_names,
        "mean_abs_shap_margin": np.round(mean_abs_shap, 6),
    }).sort_values(by="mean_abs_shap_margin", ascending=False).reset_index(drop=True)
    global_imp_df["rank"] = range(1, len(global_imp_df) + 1)

    global_csv_out = tables_dir / "stage7_shap_global_importance.csv"
    global_imp_df.to_csv(global_csv_out, index=False)
    print(f"Saved global SHAP importance to {global_csv_out}")

    # Plotly interactive global summary chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=global_imp_df["mean_abs_shap_margin"].head(15)[::-1],
        y=global_imp_df["feature"].head(15)[::-1],
        orientation="h",
        marker=dict(color="#1f77b4"),
    ))
    fig.update_layout(
        title="Top 15 Global SHAP Feature Importances (Mean |SHAP Margin Contribution|) - XGBoost",
        xaxis_title="Mean |SHAP Value| (Margin Space)",
        yaxis_title="Feature",
        template="plotly_white",
        height=500,
    )
    fig_html = figures_dir / "shap_global_importance.html"
    fig_json = figures_dir / "shap_global_importance.json"
    fig.write_html(str(fig_html))
    with open(fig_json, "w", encoding="utf-8") as f:
        f.write(fig.to_json())
    print(f"Saved global importance figure to {fig_html}")

    # 5. Local Explanation Archetypes (from authorized validation data only)
    print("\n--- Extracting Prototypical Local Explanation Test Cases from e2_val ---")
    df_val_meta = pd.read_parquet(processed_dir / "e2_val.parquet", columns=["url_raw", "label"])
    val_probs = pipeline.predict_proba(df_e2_val[raw_feature_cols])[:, 1]
    val_labels = df_val_meta["label"].to_numpy()

    # Define archetype criteria
    high_phish_idx = int(np.where((val_labels == 1) & (val_probs > 0.95))[0][0])
    high_legit_idx = int(np.where((val_labels == 0) & (val_probs < 0.05))[0][0])
    # Borderline: closest to threshold 0.394522
    dist_to_thresh = np.abs(val_probs - frozen_threshold)
    borderline_idx = int(np.argmin(dist_to_thresh))
    # False positive on val (label=0, prob >= threshold)
    fp_candidates = np.where((val_labels == 0) & (val_probs >= frozen_threshold))[0]
    fp_idx = int(fp_candidates[0]) if len(fp_candidates) > 0 else -1
    # False negative on val (label=1, prob < threshold)
    fn_candidates = np.where((val_labels == 1) & (val_probs < frozen_threshold))[0]
    fn_idx = int(fn_candidates[0]) if len(fn_candidates) > 0 else -1

    archetypes = [
        {"category": "High-Confidence Phishing", "idx": high_phish_idx},
        {"category": "High-Confidence Legitimate", "idx": high_legit_idx},
        {"category": "Borderline Decision", "idx": borderline_idx},
    ]
    if fp_idx != -1:
        archetypes.append({"category": "False Positive (Validation)", "idx": fp_idx})
    if fn_idx != -1:
        archetypes.append({"category": "False Negative (Validation)", "idx": fn_idx})

    local_explanations_output = []
    for arch in archetypes:
        idx = arch["idx"]
        row_feat = df_e2_val.iloc[[idx]][raw_feature_cols]
        url_raw = str(df_val_meta.iloc[idx]["url_raw"])
        true_label = int(val_labels[idx])
        pred_prob = float(val_probs[idx])
        pred_decision = int(pred_prob >= frozen_threshold)

        explanation = explain_prediction(
            pipeline=pipeline,
            explainer=explainer,
            feature_vector=row_feat,
            raw_feature_names=raw_feature_names,
            raw_to_trans_indices=raw_to_trans_indices,
            feature_config=feature_config,
            top_n=5,
        )

        local_explanations_output.append({
            "archetype": arch["category"],
            "url_raw": url_raw,
            "true_label": true_label,
            "predicted_label": pred_decision,
            "phishing_probability": round(pred_prob, 4),
            "decision_threshold": round(frozen_threshold, 4),
            "explanation": explanation,
        })

    local_out = tables_dir / "stage7_local_explanations_sample.json"
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(local_explanations_output, f, indent=2)
    print(f"Saved local explanation archetypes to {local_out}")

    total_elapsed = round(time.time() - t0, 2)
    summary_manifest = {
        "stage": 7,
        "status": "COMPLETED",
        "final_model": "xgboost",
        "model_file": str(model_path),
        "decision_threshold": frozen_threshold,
        "feature_count_raw": len(raw_feature_names),
        "feature_count_transformed": len(explainer.data[0]),
        "background_sample_rows": len(bg_sample),
        "global_importance_samples": len(val_eval_sample),
        "max_additivity_error": max_agg_err,
        "elapsed_seconds": total_elapsed,
    }
    with open(tables_dir / "stage7_execution_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_manifest, f, indent=2)

    print("\n" + "=" * 70)
    print(f"STAGE 7 EXPLAINABILITY PIPELINE COMPLETED in {total_elapsed}s")
    print("=" * 70)
    return summary_manifest


if __name__ == "__main__":
    run_stage7_pipeline()
