"""
main.py — Phishing Detection & Research Dashboard
===================================================
Stage 8 Streamlit multi-page application.

Entry point / Overview page.
Run with:
    streamlit run app/main.py

Decision D6: Local-only deployment (localhost).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path for src imports
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Page configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phishing Detection & Research Dashboard",
    page_icon="🎣",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    div[data-testid="metric-container"] {
        background: #1A1D27;
        border: 1px solid #2A2D3A;
        border-radius: 12px;
        padding: 16px;
    }

    section[data-testid="stSidebar"] {
        background: #0D0F18 !important;
        border-right: 1px solid #2A2D3A;
    }

    hr { border-color: #2A2D3A !important; }

    .badge-phish {
        display: inline-block; padding: 3px 10px; border-radius: 20px;
        background: #7B1A1A; color: #FF6B6B; font-weight: 600; font-size: 0.85rem;
    }
    .badge-legit {
        display: inline-block; padding: 3px 10px; border-radius: 20px;
        background: #1A4A2A; color: #4ECDC4; font-weight: 600; font-size: 0.85rem;
    }
    .disclaimer-box {
        background: #1E1A10; border-left: 3px solid #E05A2B;
        padding: 10px 14px; border-radius: 4px;
        font-size: 0.82rem; color: #C8B88A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Shared artifact loaders (cached) ────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model_and_explainer():
    """Load frozen pipeline, SHAP explainer, and background sample once."""
    import joblib
    import yaml

    model_path = _ROOT / "models" / "e2_xgboost.joblib"
    pipeline = joblib.load(str(model_path))

    config_path = _ROOT / "config" / "features.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        feature_config = yaml.safe_load(f)

    threshold_path = _ROOT / "results" / "frozen" / "e2_xgboost_threshold.json"
    with open(threshold_path, "r", encoding="utf-8") as f:
        thresh_data = json.load(f)
    threshold = float(thresh_data.get("frozen_threshold", thresh_data.get("threshold", 0.394522)))

    # SHAP background — use results/tables copy (not .gitignored models/ copy)
    bg_path = _ROOT / "results" / "tables" / "shap_background_sample.parquet"
    if not bg_path.exists():
        return pipeline, threshold, feature_config, None, None, None

    from src.explain import build_shap_explainer
    bg_df = pd.read_parquet(bg_path)
    explainer, raw_feature_names, raw_to_trans_indices = build_shap_explainer(pipeline, bg_df)
    return pipeline, threshold, feature_config, explainer, raw_feature_names, raw_to_trans_indices


# ── Overview page ────────────────────────────────────────────────────────────

def render_overview():
    st.title("🎣 Phishing Detection & Research Dashboard")
    st.markdown(
        "**Cross-Source and Temporal Generalization of Lightweight Machine "
        "Learning for Phishing URL Detection** — University Course Project"
    )
    st.divider()

    final_sel = load_json(str(_ROOT / "results" / "frozen" / "final_model_selection.json"))
    exec_s7 = load_json(str(_ROOT / "results" / "tables" / "stage7_execution_summary.json"))
    pop_overlap = load_json(str(_ROOT / "results" / "tables" / "stage5_population_overlap_report.json"))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Final Model", "XGBoost (D5)")
    with col2:
        winning = final_sel.get("winning_metrics", {})
        st.metric("Frozen Threshold", f"{winning.get('threshold', 0.3945):.4f}")
    with col3:
        st.metric("E2 Val PR-AUC", f"{winning.get('pr_auc', 0.8577):.4f}")
    with col4:
        st.metric("SHAP Additivity Error", f"{exec_s7.get('max_additivity_error', 0):.2e}")

    st.divider()

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.subheader("📋 Research Objective")
        st.markdown(
            """
            > Does a lightweight, URL-only phishing detector that performs well on a
            > **conventional split** still work on **later URLs** and on **URLs from a different source**?

            **Positive class = phishing = label 1** throughout all experiments.
            """
        )

        st.subheader("🗂️ Datasets")
        st.markdown(
            """
            | Dataset | Source | License |
            |---------|--------|---------|
            | **Source A** — PhreshPhish | Hugging Face `phreshphish/phreshphish` | CC BY 4.0 |
            | **Source B** — PhiUSIIL | UCI / Mendeley Dataset ID 967 | CC BY 4.0 |

            Source B original label convention: `1 = legitimate, 0 = phishing` — **flipped** in all experiments.
            Only `url` and `label` (and `date` for Source A) columns are used.
            No HTML content, WHOIS, DNS, or HTTP features.
            """
        )

        st.subheader("🔬 Evaluation Protocol")
        st.markdown(
            """
            | Exp | Description |
            |-----|-------------|
            | **E1 Internal** | Domain-grouped 70/15/15 split within Source A |
            | **E2 Temporal** | Chronological: Train Jul 2024–Mar 2025 · Val Apr–Aug 2025 · Test Sep–Dec 2025 |
            | **E3a A→B** | Trained on E2 train, evaluated on Source B held-out (`B_test`) |
            | **E3b B→A** | Trained on Source B development set, evaluated on E2 test period |
            """
        )

    with col_b:
        st.subheader("🏆 Key Findings")

        test_metrics = load_csv(str(_ROOT / "results" / "tables" / "stage5_all_test_metrics.csv"))
        xgb_e2 = test_metrics[
            (test_metrics["model"] == "xgboost") & (test_metrics["setting"] == "e2_temporal_test")
        ].iloc[0]
        xgb_e3a = test_metrics[
            (test_metrics["model"] == "xgboost") & (test_metrics["setting"] == "e3a_cross_source_primary")
        ].iloc[0]

        st.markdown(
            f"""
            - **E2 temporal (XGBoost):** ROC-AUC = `{xgb_e2['roc_auc']:.4f}`, PR-AUC = `{xgb_e2['pr_auc']:.4f}`,
              F1 = `{xgb_e2['f1']:.4f}` — modest degradation from E1 baseline.
            - **E3a cross-source A→B (XGBoost):** PR-AUC drops to `{xgb_e3a['pr_auc']:.4f}` (primary variant).
              FPR rises sharply to `{xgb_e3a['fpr']:.4f}` — severe source-shift.
            - **E3b cross-source B→A:** Near-1.0 FPR across all models — B→A transfer fails completely.
            - **Top SHAP features:** `path_length`, `tld_category`, `hyphen_count_total`, `host_length`.
            - **E3b ↔ E2 test overlap:** E3b primary test set overlaps E2 test at
              `{pop_overlap['e3b_primary_overlap_pct']:.2f}%` — these results are **not statistically independent**.
            """
        )

        st.subheader("🧬 Model Architecture")
        st.code(
            "URL string (inert)\n"
            "  → canonicalize_url()         # lowercase host, strip scheme/www\n"
            "  → extract_features()         # 28 deterministic, URL-string-only features\n"
            "  → ColumnTransformer          # StandardScaler (27 numerics)\n"
            "                               # + OneHotEncoder (tld_category → 22 cols)\n"
            "  → XGBClassifier              # max_depth=10, lr=0.1, subsample=0.8\n"
            "  → probability score\n"
            "  → threshold = 0.3945         # frozen on e2_val (maximizes F1)\n"
            "  → binary label               # 1 = phishing, 0 = legitimate",
            language="text",
        )

    st.divider()
    st.markdown(
        '<div class="disclaimer-box">⚠️ This dashboard reads saved research artifacts only. '
        'All submitted URLs are treated as inert strings — no DNS lookups, HTTP fetches, or web rendering. '
        'Predictions are URL-based ML risk assessments, not forensic proof of safety or malice.</div>',
        unsafe_allow_html=True,
    )


render_overview()
