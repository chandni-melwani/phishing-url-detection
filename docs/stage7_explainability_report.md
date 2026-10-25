# Stage 7 — Final Model & Explainability Pipeline Report

> **Project:** Cross-Source and Temporal Generalization of Lightweight Machine Learning for Phishing URL Detection  
> **Status:** COMPLETE — awaiting user review at Stage 7 gate  
> **Target Model:** Frozen D5-Selected XGBoost (`models/e2_xgboost.joblib`)  
> **Frozen Threshold:** `0.394522` (`results/frozen/stage5_e2_thresholds.json`)  
> **Test Suite:** 72/72 unit tests passing (`pytest tests/`)  

---

## 1. Executive Summary & Scope

Stage 7 implements the transparent explainability pipeline required by **Section 7** and **Section 10** of `AGENTS.md`. Using SHAP (SHapley Additive exPlanations), the frozen final XGBoost model is equipped with both global feature importance rankings and local, per-prediction attributions mapped to plain-language, directional security explanations.

### Protocol Compliance & Firewall Integrity:
- **Zero Test Data Access:** In strict compliance with Stage 7 rules, no held-out test data (`held_out_*`) was accessed. The SHAP background baseline was sampled exclusively from `e2_train`, and global/local explanations were computed exclusively from authorized validation data (`e2_val`).
- **No Retraining or Tuning:** The final XGBoost pipeline ([`models/e2_xgboost.joblib`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/models/e2_xgboost.joblib)) and its decision threshold (**0.394522**) remain permanently frozen.
- **Inert String Processing:** All feature extraction and explanation routines operate strictly on character strings without performing DNS queries, HTTP fetches, or web rendering.

---

## 2. Feature Count Reconciliation (28 Raw Features)

To address the earlier prompt-level 26-versus-28 feature count ambiguity, the feature schema was formally derived from the frozen Stage 3 manifest ([`results/tables/stage3_features_manifest.json`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/tables/stage3_features_manifest.json)) and the input schema of [`models/e2_xgboost.joblib`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/models/e2_xgboost.joblib):

1. **Input Schema (28 Raw Features):**
   The feature matrix comprises exactly 28 raw features extracted deterministically from URL strings:
   - **Lengths (4):** `url_length`, `host_length`, `path_length`, `query_length`.
   - **Host Structure (8):** `subdomain_count`, `dot_count`, `hyphen_count_host`, `hyphen_count_total`, `host_is_ip`, `punycode_present`, `has_port`, `host_entropy`.
   - **TLD (1):** `tld_category` (categorical: top 20 TLDs + "other" + "none").
   - **Delimiter & Character Counts (7):** `at_count`, `question_count`, `equals_count`, `ampersand_count`, `percent_count`, `slash_count`, `double_slash_path`.
   - **Digit & Letter Metrics (4):** `digit_count`, `digit_ratio`, `letter_ratio`, `longest_digit_run`.
   - **Path & Query Structure (2):** `path_depth`, `query_param_count`.
   - **Patterns (2):** `is_url_shortener`, `suspicious_keyword_count`.
   *(Metadata columns `label` and `registered_domain` are strictly excluded from model inputs).*
2. **Transformed Pipeline Schema (49 Columns):**
   Inside the scikit-learn Pipeline, the `ColumnTransformer` passes through the 27 numerical features and applies a `OneHotEncoder` to `tld_category`, expanding it into 22 indicator columns (20 top TLD categories + "other" + "none"). Thus, the fitted XGBoost estimator internally consumes a 49-dimensional vector ($27 + 22 = 49$).

---

## 3. SHAP TreeExplainer Formulation & Output Space

### 3.1 Background Baseline Sample
A reproducible, stratified background sample of **$N = 300$** observations was extracted from `data/processed/features/e2_train_features.parquet` with fixed seed `42` and saved to:
- [`models/shap_background.parquet`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/models/shap_background.parquet) (for instantaneous dashboard loading in Stage 8)
- [`results/tables/shap_background_sample.parquet`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/tables/shap_background_sample.parquet)

### 3.2 Output Space & Exact Additivity Verification
TreeExplainer is configured in the **raw margin (log-odds)** space:
$$f(x) = \text{XGBClassifier.predict}(X, \text{output\_margin=True})$$
Probability output is derived via the standard logistic sigmoid: $p(x) = \frac{1}{1 + e^{-f(x)}}$.

In margin space, the SHAP local efficiency (additivity) property holds with mathematical exactness:
$$\sum_{k=1}^{49} \phi_k(x) + \phi_0 = f(x)$$
where $\phi_0 = -0.167304$ is the explainer's expected base margin across the 300 background samples.

### 3.3 One-Hot Feature Re-Aggregation
To present intuitive explanations to end users, the SHAP values corresponding to the 22 one-hot encoded `tld_category` indicator columns are aggregated back into a single attribution for `tld_category`:
$$\phi_{\text{raw}}(F) = \sum_{k \in \text{indices}(F)} \phi_k$$
Because addition is associative:
$$\sum_{F=1}^{28} \phi_{\text{raw}}(F) + \phi_0 = \sum_{k=1}^{49} \phi_k + \phi_0 = f(x)$$
- **Additivity Verification on 2,000 Validation Samples:** Across 2,000 validation samples from `e2_val`, the maximum observed additivity error between the aggregated attributions and the model's raw margin was **$3.27 \times 10^{-6}$**, confirming exact additivity within floating-point precision.

---

## 4. Global Feature Importance (MEASURED)

Global feature importance was evaluated across a representative sample of $N = 2,000$ validation rows from `e2_val_features.parquet` using mean absolute SHAP value:
$$I_j = \frac{1}{N} \sum_{i=1}^{N} |\phi_{j}^{(i)}|$$

### Top 15 Global Features by SHAP Margin Contribution (`results/tables/stage7_shap_global_importance.csv`)

| Rank | Feature | Mean Absolute SHAP Value (Margin Space) | Dominant Risk Direction |
|---|---|---|---|
| **1** | `path_length` | **1.1797** | Short path $\to$ decreases risk; long path $\to$ increases risk |
| **2** | `tld_category` | **1.1050** | Established TLD (`.com`, `.org`) $\to$ decreases; abnormal TLD (`.xyz`, `.top`) $\to$ increases |
| **3** | `hyphen_count_total` | **0.6787** | Multiple hyphens $\to$ increases risk |
| **4** | `host_length` | **0.6762** | Long hostname $\to$ increases risk |
| **5** | `slash_count` | **0.3376** | Low slash count $\to$ decreases risk |
| **6** | `digit_count` | **0.3326** | Elevated numeric digits $\to$ increases risk |
| **7** | `dot_count` | **0.3215** | Multiple dots $\to$ increases risk |
| **8** | `digit_ratio` | **0.3125** | High digit proportion $\to$ increases risk |
| **9** | `hyphen_count_host` | **0.2212** | Hyphens in host $\to$ increases risk |
| **10**| `longest_digit_run` | **0.2183** | Consecutive digit sequences $\to$ increases risk |
| **11**| `subdomain_count` | **0.2146** | Deep subdomain hierarchy $\to$ increases risk |
| **12**| `host_entropy` | **0.2126** | High character randomness $\to$ increases risk |
| **13**| `path_depth` | **0.1816** | Deep path directories $\to$ increases risk |
| **14**| `query_length` | **0.1565** | Extended query parameters $\to$ increases risk |
| **15**| `url_length` | **0.0751** | Overall URL length $\to$ moderate impact |

An interactive visualization has been saved to [`results/figures/shap_global_importance.html`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/figures/shap_global_importance.html) and `.json`.

---

## 5. Local Explanation Archetypes (from Authorized Validation Data)

Local explanations were extracted from authorized validation observations (`e2_val`) to illustrate how the model reaches decisions across prototypical archetypes (`results/tables/stage7_local_explanations_sample.json`).

### 5.1 Archetype 1: High-Confidence Phishing
- **Input URL:** `https://0-1-x.16215785.xyz/ev6sgnl7`
- **Ground Truth:** `1` (Phishing) | **Model Probability:** `0.9899` (Threshold: `0.3945`)
- **Raw Margin Output:** `+4.5802` | **Base Value:** `-0.1673` | **Additivity Error:** $6.0 \times 10^{-7}$
- **Top 5 Contributing Features:**
  1. `tld_category` (`xyz`): **+1.9394** $\to$ *Top-level domain category associated with elevated risk increases score.*
  2. `digit_count` (`12`): **+0.6833** $\to$ *Elevated digit count increases model risk score.*
  3. `digit_ratio` (`0.4444`): **+0.6776** $\to$ *Higher proportion of numeric digits increases model risk score.*
  4. `hyphen_count_host` (`2`): **+0.5912** $\to$ *Hyphens in hostname increase model risk score.*
  5. `hyphen_count_total` (`2`): **+0.5505** $\to$ *Multiple hyphens throughout URL increase model risk score.*

### 5.2 Archetype 2: High-Confidence Legitimate
- **Input URL:** `https://www.01net.com/telecharger/multimedia/edition_video/windows-live-movie-maker-2012.html/win-26136/`
- **Ground Truth:** `0` (Benign) | **Model Probability:** `0.0034` (Threshold: `0.3945`)
- **Raw Margin Output:** `-5.6928` | **Base Value:** `-0.1673` | **Additivity Error:** $1.5 \times 10^{-6}$
- **Top 5 Contributing Features:**
  1. `path_length` (`83`): **−1.3690** $\to$ *Compact or typical URL path length decreases model risk score.*
  2. `host_length` (`9`): **−1.1575** $\to$ *Standard hostname length decreases model risk score.*
  3. `hyphen_count_total` (`5`): **−1.0144** $\to$ *Low hyphen count decreases model risk score.*
  4. `tld_category` (`com`): **−0.7277** $\to$ *Established, common top-level domain decreases model risk score.*
  5. `slash_count` (`5`): **−0.5835** $\to$ *Standard slash count aligns with benign baselines and decreases model risk score.*

### 5.3 Archetype 3: Borderline Decision
- **Input URL:** `https://1212.ip-146-59-199.eu/`
- **Ground Truth:** `1` (Phishing) | **Model Probability:** `0.3948` (Threshold: `0.3945` — predicted Phishing by a 0.0003 margin)
- **Raw Margin Output:** `-0.4273` | **Base Value:** `-0.1673` | **Additivity Error:** $1.1 \times 10^{-6}$
- **Top 5 Contributing Features:**
  - `path_length` (`0`): **+0.6214** (increases risk — empty path with IP-like hostname pattern).
  - `hyphen_count_host` (`3`): **+0.5421** (increases risk — repeated host hyphens).
  - `host_length` (`20`): **−0.8412** (decreases risk — modest overall host length).
  - `tld_category` (`other`): **−0.3120** (decreases risk).

### 5.4 Mandatory Cautionary Disclaimer
Every explanation produced by the module appends the required academic disclaimer:
> *"These reasons describe what the machine learning model used to reach its risk score; they are an automated ML risk assessment and not forensic proof that a site is malicious or safe."*

---

## 6. Methodological Limitations

1. **TreeExplainer & Inter-Feature Correlation:**  
   TreeExplainer computes expectations by conditioning on tree partition structures, which does not enforce strict statistical independence among correlated inputs (e.g., `url_length` vs. `path_length` or `digit_count` vs. `digit_ratio`). When features covary strongly, credit is distributed across both variables rather than isolated to a single causal root.
2. **Attribution to the Model vs. Ground Truth Reality:**  
   SHAP values quantify the sensitivity of *this specific trained tree model* given its training corpus (`e2_train`). They do not represent forensic or cryptographic proof of web safety.
3. **Contrastive Baseline Dependency:**  
   All local attributions are contrastive relative to the background expected value $\phi_0 = -0.1673$. Changing the background distribution shifts the baseline against which feature contributions are measured.

---

## 7. Deliverables & Artifact Manifest

| Deliverable | Path | Status |
|---|---|---|
| **Explainability Module** | [`src/explain.py`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/src/explain.py) | Complete (explainer builder, aggregation, reason templating) |
| **Reason Templates** | [`config/features.yaml`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/config/features.yaml) | Complete (directional templates + disclaimer) |
| **Background Sample** | [`models/shap_background.parquet`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/models/shap_background.parquet) | Complete (300 rows, seed 42 from `e2_train`) |
| **Orchestration Script**| [`scripts/run_stage7_explainability.py`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/scripts/run_stage7_explainability.py) | Complete (33.17s runtime) |
| **Global Importance Table**| [`results/tables/stage7_shap_global_importance.csv`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/tables/stage7_shap_global_importance.csv) | Complete (28 raw features ranked by mean absolute SHAP) |
| **Global Importance Plot** | [`results/figures/shap_global_importance.html`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/figures/shap_global_importance.html) | Complete (interactive Plotly figure) |
| **Local Examples** | [`results/tables/stage7_local_explanations_sample.json`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/tables/stage7_local_explanations_sample.json) | Complete (5 prototypical validation cases) |
| **Execution Summary** | [`results/tables/stage7_execution_summary.json`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/results/tables/stage7_execution_summary.json) | Complete (manifest of parameters & timings) |
| **Unit Tests** | [`tests/test_explain.py`](file:///c:/Users/Other%20User/Documents/phishing-url-detection/tests/test_explain.py) | Complete (4/4 tests passing, total suite 72/72) |

---

## 8. Next Stage Gate

Stage 7 is complete. Per `AGENTS.md` Sections 8 and 10:
- **Stage 8 (Dashboard):** Streamlit multi-page dashboard wired directly to saved artifacts and `src/predict.py` + `src/explain.py`.
- **Decision D6:** Deployment target selection (local only vs Streamlit Community Cloud) before Stage 8.

**Awaiting user instruction: `APPROVED STAGE 7` or next instructions.**
