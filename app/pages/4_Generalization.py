"""
4_Generalization.py — Generalization & Degradation page
=========================================================
Shows E1 vs E2 vs E3 degradation, monthly temporal decay curves (top-3 models),
and the population overlap caveat for E3b.

All numbers from saved results/tables/ artifacts.
"""

from __future__ import annotations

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

st.set_page_config(page_title="Generalization", page_icon="📉", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .warn-box {
        background: #1E1A10; border-left: 3px solid #E05A2B;
        padding: 10px 14px; border-radius: 4px;
        font-size: 0.84rem; color: #C8B88A; margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📉 Generalization & Degradation")

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "knn": "KNN",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost ★",
}

# ── Degradation table ────────────────────────────────────────────────────────
st.subheader("📋 Degradation Table — Metric Δ vs E1 Internal Baseline")

deg = load_csv(str(_ROOT / "results" / "tables" / "stage6_degradation_matrix.csv"))
deg["model_label"] = deg["model"].map(MODEL_LABELS).fillna(deg["model"])

SETTING_ORDER = [
    "e1_internal_test",
    "e2_temporal_test",
    "e3a_cross_source_primary",
    "e3b_cross_source_primary",
]
SETTING_LABELS = {
    "e1_internal_test": "E1 Internal",
    "e2_temporal_test": "E2 Temporal",
    "e3a_cross_source_primary": "E3a A→B",
    "e3b_cross_source_primary": "E3b B→A",
}

metric_sel = st.selectbox(
    "Select headline metric to display",
    ["roc_auc", "pr_auc", "f1", "tpr_at_1pct_fpr"],
    format_func=lambda x: {
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "f1": "F1",
        "tpr_at_1pct_fpr": "TPR@1%FPR",
    }.get(x, x),
    key="deg_metric_sel",
)

delta_col = f"{metric_sel}_delta_abs"
pivot_val = deg[deg["setting"].isin(SETTING_ORDER)].pivot_table(
    index="model_label", columns="setting", values=metric_sel
)
pivot_val.columns = [SETTING_LABELS.get(c, c) for c in pivot_val.columns]

pivot_delta = deg[deg["setting"].isin(SETTING_ORDER)].pivot_table(
    index="model_label", columns="setting", values=delta_col
)
pivot_delta.columns = [SETTING_LABELS.get(c, c) + " Δ" for c in pivot_delta.columns]

combined = pd.concat([pivot_val, pivot_delta], axis=1)
# Drop redundant E1 Δ (always 0)
combined = combined.drop(columns=["E1 Internal Δ"], errors="ignore")

st.dataframe(
    combined.style.format("{:.4f}").background_gradient(
        subset=[c for c in combined.columns if "Δ" in c],
        cmap="RdYlGn_r",
        vmin=-0.6,
        vmax=0,
    ),
    use_container_width=True,
)

st.caption(
    "Δ = absolute change relative to E1 internal test baseline. "
    "Negative = degradation. "
    "E3b FPR near 1.0 — B→A transfer fails."
)

# ── Cross-Source Reference & Diagnostics ────────────────────────────────────
st.subheader("🔬 Cross-Source Transfer & In-Source Reference (XGBoost)")

st.markdown(
    """
    To evaluate whether the E3 cross-source failures reflect a failure of generalization or
    a defective model, we contrast the cross-source test results against both **Source A internal baseline**

    and an **in-source validation reference on Source B** (`b_dev_val`).
    """
)

col_ref1, col_ref2, col_ref3, col_ref4 = st.columns(4)
with col_ref1:
    st.metric(
        "Source A Baseline (E1 Test)",
        "0.9497",
        help="Internal unseen-domain generalization within PhreshPhish (held-out test)",
    )
with col_ref2:
    st.metric(
        "Source B In-Source Ref (b_dev_val)",
        "0.9123",
        help="Source B-trained model evaluated on Source B validation split (development data)",
    )
with col_ref3:
    st.metric(
        "Cross-Source A→B (E3a Test)",
        "0.4732",
        delta="-0.4765 vs E1",
        delta_color="inverse",
        help="PhreshPhish model tested on PhiUSIIL held-out test set",
    )
with col_ref4:
    st.metric(
        "Cross-Source B→A (E3b Test)",
        "0.3360",
        delta="-0.6137 vs E1",
        delta_color="inverse",
        help="PhiUSIIL model tested on PhreshPhish temporal test set",
    )

st.markdown(
    """
    **Key Takeaways:**
    - The Source B model achieves **0.9123 ROC-AUC** on its own source validation split (`b_dev_val`), confirming that it learned valid in-source features and the E3b failure is **not** due to poor model fitting or inverted label conventions.
    - Note that `b_dev_val` is a **development/validation split**, not a held-out test set; it is reported here as an in-source performance reference.
    """
)

# Load development sanity checks if available
sanity_path = _ROOT / "results" / "tables" / "stage9_cross_source_dev_sanity.csv"
if sanity_path.exists():
    st.markdown("**Development-Only Validation Diagnostics (No Held-Out Test Data):**")
    sanity_df = load_csv(str(sanity_path))
    disp_sanity = sanity_df.rename(
        columns={
            "model_id": "Model",
            "training_source": "Training Source/Split",
            "eval_split": "Eval Split",
            "eval_split_type": "Split Type",
            "rows": "Rows",
            "phishing_prevalence": "Prevalence",
            "roc_auc": "ROC-AUC",
            "note": "Interpretation",
        }
    )
    st.dataframe(
        disp_sanity.style.format({"Prevalence": "{:.2%}", "ROC-AUC": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "⚠️ Diagnostic checks evaluated exclusively on development/validation splits (b_dev_val, e2_val). "
        "These confirm the cross-source transfer failure without accessing any held-out test observations."
    )


# ── Heatmap overview ─────────────────────────────────────────────────────────
st.subheader("🌡️ Degradation Heatmap (ROC-AUC)")
heat_df = deg[deg["setting"].isin(SETTING_ORDER)].copy()
heat_df["setting_label"] = heat_df["setting"].map(SETTING_LABELS)
heat_pivot = heat_df.pivot_table(index="model_label", columns="setting_label", values="roc_auc")

fig_heat = go.Figure(
    go.Heatmap(
        z=heat_pivot.values,
        x=list(heat_pivot.columns),
        y=list(heat_pivot.index),
        colorscale="RdYlGn",
        zmin=0.2,
        zmax=1.0,
        text=[[f"{v:.3f}" for v in row] for row in heat_pivot.values],
        texttemplate="%{text}",
        colorbar={"title": "ROC-AUC"},
    )
)
fig_heat.update_layout(
    paper_bgcolor="#0F1117",
    font_color="#FAFAFA",
    height=350,
    margin=dict(l=10, r=10, t=20, b=20),
)
st.plotly_chart(fig_heat, use_container_width=True)

# ── Monthly decay curves ─────────────────────────────────────────────────────
st.divider()
st.subheader("📅 Monthly Temporal Decay Curves (E2 Test Period, Top-3 Models)")
st.markdown(
    "Top-3 models by E2 validation PR-AUC: **Random Forest**, **XGBoost ★** (D5 selection), **Decision Tree**. "
    "Note: 2025-12 has 0 phishing URLs — PR-AUC, ROC-AUC, and F1 are undefined (NaN) for that month."
)

decay = load_csv(str(_ROOT / "results" / "tables" / "stage6_monthly_decay.csv"))
decay["model_label"] = decay["model"].map(MODEL_LABELS).fillna(decay["model"])

decay_metric = st.selectbox(
    "Decay metric",
    ["pr_auc", "roc_auc", "f1", "precision", "recall"],
    format_func=lambda x: x.upper().replace("_", " "),
    key="decay_metric_sel",
)

colours = {"random_forest": "#E05A2B", "xgboost": "#4ECDC4", "decision_tree": "#F7DC6F"}
fig_decay = go.Figure()
for model_key, colour in colours.items():
    sub = decay[decay["model"] == model_key].sort_values("year_month")
    fig_decay.add_trace(
        go.Scatter(
            x=sub["year_month"],
            y=sub[decay_metric],
            mode="lines+markers",
            name=MODEL_LABELS.get(model_key, model_key),
            line={"color": colour, "width": 2},
            marker={"size": 7},
            connectgaps=False,
        )
    )
fig_decay.update_layout(
    paper_bgcolor="#0F1117",
    plot_bgcolor="#1A1D27",
    font_color="#FAFAFA",
    height=370,
    margin=dict(l=10, r=10, t=20, b=20),
    xaxis_title="Month",
    yaxis_title=decay_metric.upper().replace("_", " "),
    legend={"bgcolor": "#1A1D27", "bordercolor": "#2A2D3A"},
    yaxis={"range": [0, 1.05]},
)
st.plotly_chart(fig_decay, use_container_width=True)

# Row count per month
st.caption("Row counts per monthly test window:")
decay_rows = decay[decay["model"] == "xgboost"][["year_month", "total_rows", "phishing_rows", "benign_rows", "phishing_prevalence"]]
st.dataframe(decay_rows.rename(columns={
    "year_month": "Month", "total_rows": "Total", "phishing_rows": "Phishing",
    "benign_rows": "Benign", "phishing_prevalence": "Prevalence",
}).style.format({"Prevalence": "{:.2%}"}), use_container_width=True, hide_index=True)

# ── Population overlap caveat ─────────────────────────────────────────────────
st.divider()
pop = load_json(str(_ROOT / "results" / "tables" / "stage5_population_overlap_report.json"))
st.markdown(
    f'<div class="warn-box">⚠️ <strong>E3b ↔ E2 Population Overlap:</strong> '
    f'The E3b primary test set ({pop["e3b_primary_test_rows"]:,} rows) overlaps the E2 test set '
    f'({pop["e2_test_rows"]:,} rows) at <strong>{pop["e3b_primary_overlap_pct"]:.2f}%</strong>. '
    f'These results are <em>not statistically independent</em> and should not be compared as if evaluating on separate populations. '
    f'E3b is a cross-dataset-transfer evaluation, not a strict temporal-only comparison.</div>',
    unsafe_allow_html=True,
)
