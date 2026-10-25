"""
5_Feature_Stability.py — Feature Stability & Drift page
=========================================================
Shows:
- Global SHAP feature importance rankings (from Stage 7 artifacts).
- Permutation importance across E1/E2/E3b settings.
- Top-k Jaccard overlap and Spearman rank correlation tables.
- PSI and KS covariate drift analysis.
- Missed-URL examples from error analysis.

All data from saved results/tables/ and results/figures/ artifacts.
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

st.set_page_config(page_title="Feature Stability & Drift", page_icon="🔬", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔬 Feature Stability & Drift")

# ── SHAP Global Importance ──────────────────────────────────────────────────
st.subheader("🏆 Global Feature Importance (SHAP — mean absolute value, raw margin space)")
st.caption(
    "Computed over 2,000 validation samples from `e2_val`. "
    "One-hot `tld_category` columns aggregated back to a single attribution. "
    "Colours indicate magnitude only; direction varies per prediction."
)

shap_df = load_csv(str(_ROOT / "results" / "tables" / "stage7_shap_global_importance.csv"))
top_n_shap = st.slider("Show top N features", min_value=5, max_value=28, value=15, step=1, key="shap_top_n")
shap_top = shap_df.head(top_n_shap).sort_values("mean_abs_shap_margin")

fig_shap = go.Figure(
    go.Bar(
        x=shap_top["mean_abs_shap_margin"],
        y=shap_top["feature"],
        orientation="h",
        marker_color=px.colors.sequential.Oranges[3:],
        text=[f"{v:.4f}" for v in shap_top["mean_abs_shap_margin"]],
        textposition="outside",
    )
)
fig_shap.update_layout(
    paper_bgcolor="#0F1117",
    plot_bgcolor="#1A1D27",
    font_color="#FAFAFA",
    height=max(300, top_n_shap * 25),
    margin=dict(l=10, r=60, t=20, b=10),
    xaxis_title="Mean |SHAP| (log-odds margin — magnitude only, direction varies per URL)",
    yaxis_title="Feature",
)
st.plotly_chart(fig_shap, use_container_width=True)
st.caption("⚠️ This chart shows **attribution magnitude** (mean |SHAP|). The direction (risk-increasing vs risk-decreasing) depends on each individual URL's feature values — see the URL Analyzer page for signed per-prediction contributions.")

# ── Permutation Importance ───────────────────────────────────────────────────
st.divider()
st.subheader("🔄 Permutation Importance by Setting")

perm_e1 = load_csv(str(_ROOT / "results" / "tables" / "permutation_importance_e1_internal.csv"))
perm_e2 = load_csv(str(_ROOT / "results" / "tables" / "permutation_importance_e2_temporal.csv"))
perm_e3b = load_csv(str(_ROOT / "results" / "tables" / "permutation_importance_e3b_cross_source.csv"))

perm_tab1, perm_tab2, perm_tab3 = st.tabs(["E1 Internal", "E2 Temporal", "E3b B→A"])

def render_perm(df: pd.DataFrame, tab, title: str):
    with tab:
        df2 = df.copy()
        # Detect importance column
        imp_col = [c for c in df2.columns if "importance" in c.lower() or "mean" in c.lower()]
        feat_col = [c for c in df2.columns if "feature" in c.lower()]
        if not feat_col or not imp_col:
            st.dataframe(df2, use_container_width=True)
            return
        fc, ic = feat_col[0], imp_col[0]
        df2 = df2.sort_values(ic, ascending=False).head(15)
        fig = go.Figure(
            go.Bar(
                x=df2[ic][::-1],
                y=df2[fc][::-1],
                orientation="h",
                marker_color="#4ECDC4",
                text=[f"{v:.4f}" for v in df2[ic][::-1]],
                textposition="outside",
            )
        )
        fig.update_layout(
            title=title,
            paper_bgcolor="#0F1117",
            plot_bgcolor="#1A1D27",
            font_color="#FAFAFA",
            height=360,
            margin=dict(l=10, r=60, t=40, b=10),
            xaxis_title="Mean Permutation Importance",
        )
        st.plotly_chart(fig, use_container_width=True)

render_perm(perm_e1, perm_tab1, "Top-15 Permutation Importance — E1 Internal")
render_perm(perm_e2, perm_tab2, "Top-15 Permutation Importance — E2 Temporal")
render_perm(perm_e3b, perm_tab3, "Top-15 Permutation Importance — E3b B→A")

# ── Feature Stability ────────────────────────────────────────────────────────
st.divider()
st.subheader("📐 Feature Rank Stability (Cross-Setting)")

stab = load_json(str(_ROOT / "results" / "tables" / "stage6_feature_stability.json"))
SETTING_SHORT = {"e1_internal": "E1", "e2_temporal": "E2", "e3b_cross_source": "E3b"}

col_jac, col_spear = st.columns(2)

with col_jac:
    st.markdown("**Top-5 Jaccard Overlap**")
    jac5 = stab.get("jaccard_top5", {})
    jac_df = pd.DataFrame(jac5).rename(index=SETTING_SHORT, columns=SETTING_SHORT)
    st.dataframe(jac_df.style.format("{:.4f}").background_gradient(cmap="Greens", vmin=0, vmax=1), use_container_width=True)

with col_spear:
    st.markdown("**Spearman Rank Correlation**")
    spear = stab.get("spearman_rank_correlation", {})
    spear_df = pd.DataFrame(spear).rename(index=SETTING_SHORT, columns=SETTING_SHORT)
    st.dataframe(spear_df.style.format("{:.4f}").background_gradient(cmap="Greens", vmin=0, vmax=1), use_container_width=True)

st.subheader("Top-5 Features per Setting")
top5 = stab.get("top5_features_by_setting", {})
for setting_key, feats in top5.items():
    st.markdown(f"**{SETTING_SHORT.get(setting_key, setting_key)}:** `{'`, `'.join(feats)}`")

# ── Covariate Drift ──────────────────────────────────────────────────────────
st.divider()
st.subheader("🌊 Covariate Drift (PSI & KS Statistic)")

drift_df = load_csv(str(_ROOT / "results" / "tables" / "stage6_drift_psi_ks.csv"))
drift_sum = load_json(str(_ROOT / "results" / "tables" / "stage6_drift_summary.json"))

drift_scenario = st.selectbox(
    "Drift comparison",
    ["temporal_e2_train_vs_e2_test", "cross_source_a_to_b", "cross_source_b_to_a"],
    format_func=lambda x: {
        "temporal_e2_train_vs_e2_test": "Temporal: E2 Train → E2 Test",
        "cross_source_a_to_b": "Cross-Source: A → B",
        "cross_source_b_to_a": "Cross-Source: B → A",
    }.get(x, x),
    key="drift_scenario_sel",
)

drift_col_map = {
    "temporal_e2_train_vs_e2_test": ("psi_temporal", "ks_temporal"),
    "cross_source_a_to_b": ("psi_a_to_b", "ks_a_to_b"),
    "cross_source_b_to_a": ("psi_b_to_a", "ks_b_to_a"),
}
psi_col, ks_col = drift_col_map.get(drift_scenario, ("psi_temporal", "ks_temporal"))

if psi_col in drift_df.columns:
    drift_sub = drift_df[["feature", psi_col, ks_col]].rename(
        columns={psi_col: "PSI", ks_col: "KS statistic"}
    ).sort_values("PSI", ascending=False)

    drift_sub["Severity"] = drift_sub["PSI"].apply(
        lambda v: "🔴 Severe (>0.25)" if v > 0.25 else ("🟡 Moderate (0.1–0.25)" if v > 0.1 else "🟢 Low (<0.1)")
    )

    fig_drift = go.Figure()
    fig_drift.add_trace(
        go.Bar(
            x=drift_sub["PSI"],
            y=drift_sub["feature"],
            orientation="h",
            name="PSI",
            marker_color=[
                "#E05A2B" if v > 0.25 else ("#F7DC6F" if v > 0.1 else "#4ECDC4")
                for v in drift_sub["PSI"]
            ],
        )
    )
    fig_drift.add_vline(x=0.25, line_color="#E05A2B", line_dash="dash", line_width=1,
                        annotation_text="PSI=0.25 (Severe)", annotation_font_color="#E05A2B")
    fig_drift.add_vline(x=0.1, line_color="#F7DC6F", line_dash="dash", line_width=1,
                        annotation_text="PSI=0.10 (Moderate)", annotation_font_color="#F7DC6F")
    fig_drift.update_layout(
        paper_bgcolor="#0F1117",
        plot_bgcolor="#1A1D27",
        font_color="#FAFAFA",
        height=420,
        margin=dict(l=10, r=60, t=20, b=10),
        xaxis_title="Population Stability Index (PSI)",
        yaxis={"autorange": "reversed"},
    )
    st.plotly_chart(fig_drift, use_container_width=True)
    st.dataframe(drift_sub.style.format({"PSI": "{:.4f}", "KS statistic": "{:.4f}"}), use_container_width=True, hide_index=True)

    summary = drift_sum.get(drift_scenario, {})
    st.info(
        f"**Severe drift (PSI > 0.25):** {summary.get('severe_drift_count', '?')} features  |  "
        f"**Moderate drift (0.1–0.25):** {summary.get('moderate_drift_count', '?')} features"
    )
else:
    st.dataframe(drift_df, use_container_width=True, hide_index=True)

# ── Error analysis examples ──────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Error Analysis — Missed Phishing & False Alarms")

error_data = load_json(str(_ROOT / "results" / "tables" / "stage6_error_analysis.json"))
err_tab1, err_tab2 = st.tabs(["E2 Temporal Test", "E3 Cross-Source"])

def defang_url(url: str) -> str:
    """Defang URL for safe display (replaces http/https with hxxp/hxxps and dots with [.])"""
    if not isinstance(url, str):
        return str(url)
    u = url.strip()
    u = u.replace("https://", "hxxps://").replace("http://", "hxxp://")
    return u.replace(".", "[.]")


def render_errors(setting_key: str, tab):
    with tab:
        setting_data = error_data.get(setting_key, {})
        fn_data = setting_data.get("false_negatives", {})
        fp_data = setting_data.get("false_positives", {})

        col_fn, col_fp = st.columns(2)
        with col_fn:
            st.markdown("**❌ Missed Phishing (False Negatives) — Defanged**")
            samples = fn_data.get("samples", [])
            if samples:
                fn_df = pd.DataFrame(samples[:5])
                if "url" in fn_df.columns:
                    fn_df["url"] = fn_df["url"].apply(defang_url)
                disp_cols = [c for c in ["url", "score", "path_length", "tld_category"] if c in fn_df.columns]
                st.dataframe(fn_df[disp_cols] if disp_cols else fn_df, use_container_width=True, hide_index=True)
                patterns = fn_data.get("common_patterns", "")
                if patterns:
                    st.caption(f"Common patterns: {patterns}")
            else:
                st.info("No false-negative samples available.")

        with col_fp:
            st.markdown("**⚠️ False Alarms (False Positives) — Defanged**")
            samples = fp_data.get("samples", [])
            if samples:
                fp_df = pd.DataFrame(samples[:5])
                if "url" in fp_df.columns:
                    fp_df["url"] = fp_df["url"].apply(defang_url)
                disp_cols = [c for c in ["url", "score", "path_length", "tld_category"] if c in fp_df.columns]
                st.dataframe(fp_df[disp_cols] if disp_cols else fp_df, use_container_width=True, hide_index=True)
                patterns = fp_data.get("common_patterns", "")
                if patterns:
                    st.caption(f"Common patterns: {patterns}")
            else:
                st.info("No false-positive samples available.")


e2_key = next((k for k in error_data if "e2" in k.lower()), None)
e3_key = next((k for k in error_data if "e3" in k.lower()), None)

if e2_key:
    render_errors(e2_key, err_tab1)
else:
    with err_tab1:
        st.info("E2 error analysis data not found.")

if e3_key:
    render_errors(e3_key, err_tab2)
else:
    with err_tab2:
        st.info("E3 error analysis data not found.")
