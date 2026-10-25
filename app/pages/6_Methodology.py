"""
6_Methodology.py — Methodology & Data page
============================================
Documents the experimental protocol, datasets, feature definitions,
splits, leakage controls, metric definitions, and limitations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.main import load_csv, load_json

st.set_page_config(page_title="Methodology & Data", page_icon="📖", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📖 Methodology & Data")

tab_data, tab_features, tab_splits, tab_metrics, tab_limits = st.tabs(
    ["Datasets", "Features", "Split Protocol", "Metrics", "Limitations"]
)

# ── Datasets ─────────────────────────────────────────────────────────────────
with tab_data:
    st.subheader("Datasets")
    st.markdown(
        """
        | Property | Source A — PhreshPhish | Source B — PhiUSIIL |
        |----------|------------------------|----------------------|
        | Identifier | Hugging Face `phreshphish/phreshphish` | UCI Dataset ID 967 |
        | License | CC BY 4.0 | CC BY 4.0 |
        | Fields used | `url`, `label`, `date` | `URL`, label |
        | Label convention | Confirmed in Stage 1 audit (1 = phishing) | Original: 1 = legitimate, 0 = phishing — **flipped** to match convention |
        | Time coverage | Collected 2024-07 through 2025-12 (per `date` column) | Mostly 2023; no per-row date available |
        | Role | Internal (E1) and temporal (E2) training/evaluation; E3a training source | Independent source for cross-source evaluation (E3) |
        | HTML column | **Not downloaded or decoded** | Not applicable |
        """
    )

    st.markdown("**Data cleaning summary:**")
    clean = load_json(str(_ROOT / "results" / "tables" / "data_cleaning_summary.json"))
    st.json(clean, expanded=True)

    st.markdown("**Stage 2 split manifest:**")
    split_manifest = load_json(str(_ROOT / "results" / "tables" / "stage2_split_manifest.json"))
    for split_name, info in split_manifest.items():
        if isinstance(info, dict):
            st.markdown(f"- **{split_name}:** {json.dumps(info)}")

# ── Features ─────────────────────────────────────────────────────────────────
with tab_features:
    st.subheader("Feature Definitions (28 URL-String-Only Features)")
    st.markdown(
        """
        All features are extracted deterministically from the URL string.
        **No WHOIS, DNS lookups, HTTP requests, page content, or network calls.**
        `tldextract` is configured with its bundled PSL snapshot (`suffix_list_urls=()`).

        Features are grouped below. Decision D1 (Option A) strips `http://`, `https://`, and `www.`
        during canonicalization before feature extraction, so `scheme` and `www` are not in the core feature set.
        """
    )

    feat_manifest = load_json(str(_ROOT / "results" / "tables" / "stage3_features_manifest.json"))

    feature_groups = {
        "Lengths (4)": ["url_length", "host_length", "path_length", "query_length"],
        "Host Structure (8)": [
            "subdomain_count", "dot_count", "hyphen_count_host", "hyphen_count_total",
            "host_is_ip", "punycode_present", "has_port", "host_entropy",
        ],
        "TLD (1)": ["tld_category"],
        "Delimiter & Character Counts (7)": [
            "at_count", "question_count", "equals_count", "ampersand_count",
            "percent_count", "slash_count", "double_slash_path",
        ],
        "Digit & Letter Metrics (4)": ["digit_count", "digit_ratio", "letter_ratio", "longest_digit_run"],
        "Path & Query Structure (2)": ["path_depth", "query_param_count"],
        "Patterns (2)": ["is_url_shortener", "suspicious_keyword_count"],
    }

    for group, feats in feature_groups.items():
        with st.expander(group):
            for feat in feats:
                st.markdown(f"- **`{feat}`**")

    st.markdown(
        """
        **Pipeline transformation & Feature Count Resolution:**
        - **28 raw features** are extracted from the URL string: 27 numerical metrics and 1 categorical feature (`tld_category`).
        - The preprocessing pipeline applies `StandardScaler` to the 27 numerical features and `OneHotEncoder` to `tld_category` (producing 22 columns: top 20 TLDs + `other` + `none`).
        - Total transformed input dimension to XGBoost and other models: **49 columns**.
        - **Strict Metadata Exclusion:** `label`, `registered_domain`, `date`, `url`, and `source_id` are strictly retained as metadata only; they are never passed to the preprocessor or model.
        """
    )


# ── Split Protocol ────────────────────────────────────────────────────────────
with tab_splits:
    st.subheader("Experimental Split Protocol (Frozen in `config/protocol.yaml`)")
    st.markdown(
        """
        ### E1 — Internal Domain-Grouped Split (Source A)
        - Domain grouping by PSL registered domain (`tldextract`, bundled snapshot).
        - Stratified by label (phishing prevalence preserved across splits).
        - Fractions: **70% train / 15% validation / 15% test** (by domain group count).
        - Random seed: **42**.
        - No domain appears in more than one split.

        ### E2 — Temporal Chronological Split (Source A)
        - **Train:** July 2024 – March 2025
        - **Validation:** April 2025 – August 2025
        - **Test:** September 2025 – December 2025
        - Boundaries at month edges. Exact and near-duplicates removed across periods.
        - **Domain Recurrence:** Domains that appear across multiple time periods are **explicitly permitted and retained** (chronological time ordering is the operational constraint, mirroring real-world deployment).
        - **December 2025 Prevalence:** PhreshPhish contains 0 phishing-labelled URLs in December 2025 (prevalence = 0.00%); consequently, ROC-AUC, PR-AUC, and F1 are mathematically undefined (NaN) for that individual month.

        ### E3a — Cross-Source A→B
        - Train on E2 train period. Validate on E2 validation period.
        - Test on `B_test` (held-out ~30% domain-group split of Source B, created in Stage 2).
        - **Primary variant:** removes exact + normalized-URL duplicates between A train and B_test.
        - **Sensitivity variant:** also removes registered-domain overlap.

        ### E3b — Cross-Source B→A
        - Train on `B_dev_train` (~70% of B_dev). Validate on `B_dev_val` (~30% of B_dev).
        - Test on E2 test period (Source A).
        - Same primary/sensitivity duplicate-removal variants.
        - ⚠️ **Population Overlap:** The E3b primary test set overlaps the E2 test set at **~99.99%**; E3b is not an independent population from E2.

        ### Source B Firewall
        - `B_test` was created in Stage 2 and kept strictly held-out.
        - No feature-label diagnostics, shortcut checks, or scheme/www analyses were run on `B_test`.
        - `B_dev` was used for all diagnostic and development work on Source B.
        """
    )

# ── Metrics ──────────────────────────────────────────────────────────────────
with tab_metrics:
    st.subheader("Metric Definitions")
    st.markdown(
        """
        All metrics use **phishing = positive class = label 1**.

        | Metric | Formula / Definition |
        |--------|----------------------|
        | Precision | TP / (TP + FP) |
        | Recall (TPR) | TP / (TP + FN) |
        | F1 | 2 × Precision × Recall / (Precision + Recall) |
        | PR-AUC | Area under the Precision-Recall curve (average_precision_score) |
        | ROC-AUC | Area under the Receiver Operating Characteristic curve |
        | FNR | FN / (FN + TP) = 1 − Recall. Missed phishing rate. |
        | FPR | FP / (FP + TN). False alarm rate. |
        | TPR @ 1% FPR | True positive rate at the operating point where FPR = 1% |
        | Phishing Prevalence | Fraction of rows labelled phishing in the evaluation set |

        **Headline metrics for cross-set comparison:** TPR@1%FPR and ROC-AUC are prevalence-robust.
        PR-AUC is reported alongside phishing prevalence because it is not comparable across sets with different prevalence.

        **Threshold selection (D3 — Option A):** The decision threshold that maximizes F1 on the designated validation set.
        For cross-source experiments (E3a, E3b), the threshold is selected on the source-side validation set and
        carried unchanged to the target-source test set.

        **Degradation:** (E1 metric − shifted-experiment metric), reported as absolute Δ and relative %.
        """
    )

# ── Limitations ───────────────────────────────────────────────────────────────
with tab_limits:
    st.subheader("Limitations & Caveats")
    st.markdown(
        """
        1. **URL-only features.** The pipeline uses only the URL string — no page content, WHOIS, DNS,
           certificates, or screenshot signals. This limits recall for phishing URLs that appear lexically
           similar to legitimate domains.

        2. **E3b transfer failure & Path-Structure Hypothesis.** All models fail catastrophically when trained on
           Source B and tested on Source A (E3b), with FPR near 1.0. Analysis reveals that Source B benign URLs
           have virtually zero path length/slashes while Source A benign URLs have non-zero paths; the trees split
           heavily on path presence. Note that this proposed path-structure explanation is a **well-supported hypothesis**,
           not proven mathematical causation.

        3. **E3 is not a pure source-effect test.** Both source shift and (partial) time shift are
           confounded in E3. Results are labelled "cross-dataset transfer under combined shift."

        4. **E3b ↔ E2 population overlap.** E3b primary and sensitivity test sets are nested subsets of
           the E2 test population (~99.99% overlap). E3b is not an independent evaluation population from E2.

        5. **E2 Domain Recurrence.** E2 enforces strict chronological ordering, but registered domains that appear
           in multiple time periods are intentionally retained to mirror operational reality.

        6. **December 2025 Prevalence.** PhreshPhish has 0 phishing rows in December 2025; ranking metrics (PR-AUC, ROC-AUC)
           cannot be calculated for that month.

        7. **Isolation Forest Gated Extension.** Isolation Forest was **not run**; it was an optional gated extension
           in the project specification that was excluded to keep the focus on the supervised evaluation protocol.

        8. **SHAP baseline dependency.** All local SHAP attributions are contrastive relative to the
           300-row background sample from `e2_train`. Changing the background shifts absolute attribution values.

        9. **PhiUSIIL collection date.** Source B rows are mostly from 2023 with no per-row date,
           so temporal analysis is not possible on Source B.

        10. **KNN subsample (D4).** KNN training used a stratified 10% subsample. Full-dataset KNN
            performance may differ.

        11. **Frozen model versions.** Models were serialized under scikit-learn 1.5.2. Loading under
            a different version may produce `InconsistentVersionWarning`. Results were validated under
            the project `.venv` environment.
        """
    )
