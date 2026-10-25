"""
3_Model_Evaluation.py — Model Evaluation page
===============================================
Displays test-set metrics for all six supervised models across E1, E2, and E3
experiments: Precision, Recall, F1, PR-AUC, ROC-AUC, FNR, FPR, TPR@1%FPR,
confusion matrices, and latency.

All numbers are read from saved results/tables/ artifacts. No models are loaded
or re-evaluated on this page.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.main import load_csv, load_json

st.set_page_config(page_title="Model Evaluation", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    div[data-testid="metric-container"] {
        background: #1A1D27; border: 1px solid #2A2D3A;
        border-radius: 12px; padding: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Model Evaluation")
st.markdown("All six supervised models evaluated on held-out test sets. Numbers come from saved `results/` artifacts.")

# ── Load data ────────────────────────────────────────────────────────────────
metrics_df = load_csv(str(_ROOT / "results" / "tables" / "stage5_all_test_metrics.csv"))
cms = load_json(str(_ROOT / "results" / "tables" / "stage5_all_test_confusion_matrices.json"))

MODEL_ORDER = ["logistic_regression", "linear_svm", "knn", "decision_tree", "random_forest", "xgboost"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "knn": "KNN",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost ★",
}
SETTING_MAP = {
    "e1_internal_test": "E1 Internal",
    "e2_temporal_test": "E2 Temporal",
    "e3a_cross_source_primary": "E3a A→B (primary)",
    "e3a_cross_source_sensitivity": "E3a A→B (sensitivity)",
    "e3b_cross_source_primary": "E3b B→A (primary)",
    "e3b_cross_source_sensitivity": "E3b B→A (sensitivity)",
}

metrics_df["model_label"] = metrics_df["model"].map(MODEL_LABELS).fillna(metrics_df["model"])
metrics_df["setting_label"] = metrics_df["setting"].map(SETTING_MAP).fillna(metrics_df["setting"])

# ── Experiment selector ──────────────────────────────────────────────────────
tab_e1, tab_e2, tab_e3a, tab_e3b = st.tabs(["E1 Internal", "E2 Temporal", "E3a A→B", "E3b B→A"])

DISPLAY_COLS = {
    "model_label": "Model",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "fnr": "FNR",
    "fpr": "FPR",
    "tpr_at_1pct_fpr": "TPR@1%FPR",
    "phishing_prevalence": "Prevalence",
    "latency_p95_ms": "p95 Latency (ms)",
}

HIGHLIGHT_COLS = ["pr_auc", "roc_auc", "f1", "tpr_at_1pct_fpr"]


def render_metrics_tab(setting_key: str, tab, note: str = ""):
    with tab:
        subset = metrics_df[metrics_df["setting"] == setting_key].copy()
        if subset.empty:
            st.info("No data for this setting.")
            return

        if note:
            st.info(note)

        prevalence = subset["phishing_prevalence"].iloc[0]
        st.caption(f"Phishing prevalence: **{prevalence:.1%}**  |  PR-AUC comparisons are only meaningful at the same prevalence.")

        display = subset[list(DISPLAY_COLS.keys())].rename(columns=DISPLAY_COLS)

        # Format floats
        float_cols = [v for k, v in DISPLAY_COLS.items() if k not in ("model_label",)]
        styled = display.style.format({c: "{:.4f}" for c in float_cols if c in display.columns})
        styled = styled.highlight_max(
            subset=["PR-AUC", "ROC-AUC", "F1", "TPR@1%FPR"],
            color="#1A3A2A",
            axis=0,
        ).highlight_min(
            subset=["FNR", "FPR"],
            color="#1A3A2A",
            axis=0,
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

        # Bar chart — PR-AUC and ROC-AUC side by side
        st.subheader("PR-AUC and ROC-AUC by Model")
        fig = go.Figure()
        for metric, colour, name in [
            ("pr_auc", "#E05A2B", "PR-AUC"),
            ("roc_auc", "#4ECDC4", "ROC-AUC"),
        ]:
            fig.add_trace(
                go.Bar(
                    name=name,
                    x=subset["model_label"],
                    y=subset[metric],
                    marker_color=colour,
                    text=[f"{v:.4f}" for v in subset[metric]],
                    textposition="outside",
                )
            )
        fig.update_layout(
            barmode="group",
            paper_bgcolor="#0F1117",
            plot_bgcolor="#1A1D27",
            font_color="#FAFAFA",
            height=350,
            margin=dict(l=10, r=10, t=20, b=20),
            yaxis={"range": [0, 1.05]},
        )
        st.plotly_chart(fig, use_container_width=True)

        # Confusion matrices
        st.subheader("Confusion Matrices")
        cm_cols = st.columns(min(3, len(subset)))
        for idx, (_, row) in enumerate(subset.iterrows()):
            model_key = f"{setting_key}_{row['model']}"
            cm_data = cms.get(model_key)
            if cm_data is None:
                continue
            with cm_cols[idx % 3]:
                cm_arr = [[cm_data.get("tn", 0), cm_data.get("fp", 0)],
                           [cm_data.get("fn", 0), cm_data.get("tp", 0)]]
                cm_fig = go.Figure(
                    go.Heatmap(
                        z=cm_arr,
                        x=["Pred Legit", "Pred Phish"],
                        y=["True Legit", "True Phish"],
                        colorscale=[[0, "#1A1D27"], [1, "#E05A2B"]],
                        text=[[str(v) for v in r] for r in cm_arr],
                        texttemplate="%{text}",
                        showscale=False,
                    )
                )
                cm_fig.update_layout(
                    title=MODEL_LABELS.get(row["model"], row["model"]),
                    paper_bgcolor="#0F1117",
                    font_color="#FAFAFA",
                    height=220,
                    margin=dict(l=5, r=5, t=35, b=5),
                )
                st.plotly_chart(cm_fig, use_container_width=True)


render_metrics_tab("e1_internal_test", tab_e1)
render_metrics_tab("e2_temporal_test", tab_e2)
render_metrics_tab(
    "e3a_cross_source_primary", tab_e3a,
    note="E3a primary: overlap removed by exact + normalized URL deduplication. "
         "E3a sensitivity: also removes registered-domain overlap.",
)
render_metrics_tab(
    "e3b_cross_source_primary", tab_e3b,
    note="⚠️ E3b B→A FPR is near 1.0 across all models — B→A transfer fails completely. "
         "E3b primary test set overlaps E2 test at ~99.99%; these results are not statistically independent.",
)

# ── Efficiency table ─────────────────────────────────────────────────────────
st.divider()
st.subheader("⚡ Model Efficiency Summary")
eff = load_csv(str(_ROOT / "results" / "tables" / "stage6_efficiency_summary.csv"))
eff["model_label"] = eff["model"].map(MODEL_LABELS).fillna(eff["model"])
st.dataframe(
    eff[["model_label", "e2_train_time_s", "e2_latency_median_ms", "e2_latency_p95_ms",
         "e2_throughput_urls_per_sec", "e2_model_size_mb"]]
    .rename(columns={
        "model_label": "Model",
        "e2_train_time_s": "Train Time (s)",
        "e2_latency_median_ms": "Latency Median (ms)",
        "e2_latency_p95_ms": "Latency p95 (ms)",
        "e2_throughput_urls_per_sec": "Throughput (URLs/s)",
        "e2_model_size_mb": "Model Size (MB)",
    }),
    use_container_width=True,
    hide_index=True,
)
