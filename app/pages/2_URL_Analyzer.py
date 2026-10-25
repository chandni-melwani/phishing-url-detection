"""
2_URL_Analyzer.py — URL Analyzer page
======================================
Accepts a URL string, runs it through the frozen prediction pipeline,
displays the risk score, extracted features, and top-5 SHAP explanations.

Network-safety contract:
- URL is treated as an inert string; never fetched, resolved, or rendered.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.main import load_json, load_model_and_explainer

st.set_page_config(page_title="URL Analyzer", page_icon="🔍", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    div[data-testid="metric-container"] {
        background: #1A1D27; border: 1px solid #2A2D3A;
        border-radius: 12px; padding: 16px;
    }
    .disclaimer-box {
        background: #1E1A10; border-left: 3px solid #E05A2B;
        padding: 10px 14px; border-radius: 4px;
        font-size: 0.82rem; color: #C8B88A; margin-top: 12px;
    }
    .feature-table td { font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔍 URL Analyzer")
st.markdown(
    "Enter any URL below. It is processed **locally as an inert string** — "
    "no network requests are made."
)

st.markdown(
    """
    <div class="disclaimer-box" style="margin-bottom: 14px;">
    ℹ️ <strong>Model Scope & Distribution Notice:</strong> The model was trained on PhreshPhish data
    collected during 2024–2025. Cross-source experiments showed unreliable ranking performance on a different
    data source, so scores for unusual URLs or URLs unlike the training data may be unreliable.
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Load model artifacts ─────────────────────────────────────────────────────
with st.spinner("Loading frozen model…"):
    pipeline, threshold, feature_config, explainer, raw_feature_names, raw_to_trans_indices = (
        load_model_and_explainer()
    )

# ── Input ────────────────────────────────────────────────────────────────────
url_input = st.text_input(
    "URL to analyze",
    placeholder="https://example.com/path?q=value",
    key="url_analyzer_input",
)

analyze_btn = st.button("Analyze URL", type="primary", key="analyze_btn")

if analyze_btn and url_input.strip():
    from src.predict import predict_url

    with st.spinner("Extracting features and scoring…"):
        result = predict_url(
            url=url_input.strip(),
            pipeline=pipeline,
            threshold=threshold,
            feature_config=feature_config,
            explainer=explainer,
            raw_feature_names=raw_feature_names,
            raw_to_trans_indices=raw_to_trans_indices,
            top_n_explanations=5,
        )

    score = result["score"]
    label = result["label"]
    features = result["features"]

    st.divider()

    # ── Risk gauge ───────────────────────────────────────────────────────────
    col_gauge, col_verdict = st.columns([1, 1])

    with col_gauge:
        gauge_color = "#E05A2B" if label == 1 else "#4ECDC4"
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(score * 100, 1),
                number={"suffix": "%", "font": {"size": 28, "color": gauge_color}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888"},
                    "bar": {"color": gauge_color, "thickness": 0.25},
                    "bgcolor": "#1A1D27",
                    "bordercolor": "#2A2D3A",
                    "steps": [
                        {"range": [0, 39.45], "color": "#1A4A2A"},
                        {"range": [39.45, 100], "color": "#4A1A1A"},
                    ],
                    "threshold": {
                        "line": {"color": "#FFFFFF", "width": 2},
                        "thickness": 0.8,
                        "value": threshold * 100,
                    },
                },
                title={"text": "Phishing Risk Score", "font": {"size": 15}},
            )
        )
        fig.update_layout(
            paper_bgcolor="#0F1117",
            font_color="#FAFAFA",
            height=260,
            margin=dict(l=20, r=20, t=40, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_verdict:
        st.subheader("Verdict")
        if label == 1:
            st.markdown(
                '<span style="font-size:2rem">🚨</span> '
                '<span style="color:#FF6B6B;font-size:1.4rem;font-weight:700">PHISHING</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span style="font-size:2rem">✅</span> '
                '<span style="color:#4ECDC4;font-size:1.4rem;font-weight:700">LEGITIMATE</span>',
                unsafe_allow_html=True,
            )

        st.metric("Phishing Probability", f"{score:.4f}")
        st.metric("Decision Threshold", f"{threshold:.4f}")
        st.metric("Canonical URL", result["canonical_url"][:80] + ("…" if len(result["canonical_url"]) > 80 else ""))

    # ── SHAP Explanations ────────────────────────────────────────────────────
    st.divider()
    st.subheader("🧩 Top Feature Contributions (SHAP — raw margin / log-odds space)")

    explanations = result.get("explanations", [])
    if explanations:
        # Bar chart — signed contributions with direction colour
        feat_labels = [e["feature"] for e in explanations]
        contribs = [e["contribution"] for e in explanations]
        colours = ["#E05A2B" if c > 0 else "#4ECDC4" for c in contribs]

        fig2 = go.Figure(
            go.Bar(
                x=contribs,
                y=feat_labels,
                orientation="h",
                marker_color=colours,
                text=[f"{c:+.4f}" for c in contribs],
                textposition="outside",
            )
        )
        fig2.add_vline(x=0, line_color="#888", line_width=1)
        fig2.update_layout(
            title="Signed SHAP contributions (positive = increases phishing risk)",
            paper_bgcolor="#0F1117",
            plot_bgcolor="#1A1D27",
            font_color="#FAFAFA",
            height=320,
            margin=dict(l=10, r=40, t=50, b=10),
            xaxis_title="SHAP value (log-odds margin)",
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Table of reasons
        reasons_df = pd.DataFrame([
            {
                "Feature": e["feature"],
                "Value": e["value"],
                "SHAP (log-odds)": f"{e['contribution']:+.4f}",
                "Direction": e["direction"],
                "Plain-language reason": e["reason"],
            }
            for e in explanations
        ])
        st.dataframe(reasons_df, use_container_width=True, hide_index=True)
    else:
        st.info("SHAP explainer not available. Background sample not found.")

    # ── Feature table ────────────────────────────────────────────────────────
    st.divider()
    with st.expander("📊 All Extracted Features (28 raw features)", expanded=False):
        feat_df = pd.DataFrame(
            [{"Feature": k, "Value": v} for k, v in features.items()]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # ── Disclaimer ───────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="disclaimer-box">⚠️ {result["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )

elif analyze_btn and not url_input.strip():
    st.warning("Please enter a URL to analyze.")
