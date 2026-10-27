# Phishing URL Detection — Research & Dashboard

**Cross-Source and Temporal Generalization of Lightweight Machine Learning for Phishing URL Detection**

*University Course Project — Comprehensive Evaluation of Lightweight, URL-String-Only Machine Learning under Temporal and Cross-Source Distribution Shifts.*

---

## 1. Project Purpose & Research Question

**Research Question:** Does a lightweight, URL-only machine learning phishing detector that performs well on a conventional domain-grouped split still generalize to later URLs collected over time (temporal shift) and to URLs originating from an entirely independent data source (cross-source transfer)?

### Core Methodology & Constraints
- **Strictly URL-Only:** All 28 features are derived deterministically from the raw URL string alone. **Zero network calls** — no WHOIS queries, DNS resolutions, HTTP requests, page content scraping, DOM parsing, or screenshot rendering are performed at any stage.
- **Safety Protocol:** URLs are treated at all times as inert text strings and defanged (`hxxp`, `[.]`) when displayed.
- **Strict Test Firewall:** All data transformations, scalers, encoders, and decision thresholds are fitted/selected exclusively on development/validation data before evaluating on held-out test splits.

---

## 2. Key Research Findings

1. **High Internal Generalization (E1):** On a domain-grouped, stratified split (~70/15/15) of Source A (PhreshPhish), supervised models generalize well across unseen registered domains. The final selected model (**XGBoost**, Decision D5) achieved:
   - **ROC-AUC:** `0.9497`
   - **PR-AUC:** `0.8504` (at 28.53% test phishing prevalence)
   - **F1 Score:** `0.7818`
   - **TPR @ 1% FPR:** `0.5898`
2. **Modest, Progressive Temporal Decay (E2):** When trained chronologically on older URLs (Jul 2024 – Mar 2025) and tested on future months (Sep 2025 – Dec 2025), performance degrades moderately:
   - **ROC-AUC:** Drops by `0.0329` to `0.9168`
   - **TPR @ 1% FPR:** Drops by `0.2094` to `0.3804`
   - Monthly decay curves indicate that degradation correlates with seasonal changes and emerging domain trends (`tld_category` PSI = `0.4954`).
3. **Severe Cross-Source Transfer Failure (E3a & E3b):**
   - **E3a (PhreshPhish $\to$ PhiUSIIL):** Testing the Source A model on held-out Source B URLs results in near-random ranking (**ROC-AUC: `0.4732`**), indicating that feature distributions learned on one platform do not translate to independent collections.
   - **E3b (PhiUSIIL $\to$ PhreshPhish):** Testing the Source B model on Source A causes a catastrophic failure (**ROC-AUC: `0.3360`**, **FPR: `1.0000`**; 100,168 of 100,168 benign URLs misclassified as phishing).
   - **Path-Structure Hypothesis:** In Source B, benign URLs are predominantly homepage roots (`path_length = 0`, `slash_count = 0`), causing tree models to memorize path presence as a proxy for phishing. When evaluated on Source A (where benign URLs include deep paths, mean `path_length = 35.39`), every benign URL triggers false alarm.
   - **Model Verification:** The B-trained XGBoost model achieves **`0.9123` ROC-AUC** on its own validation split (`b_dev_val`), confirming that the failure is genuine distributional domain shift, not model underfitting or inverted label mapping.

---

## 3. Prerequisites & Environment

- **Operating System:** Windows 10/11 x64 (or Linux/macOS)
- **Python Version:** Python 3.12 (tested on Python 3.12.8)
- **Memory:** Minimum 4 GB RAM recommended
- **Dependencies:** All pins defined in [`requirements.txt`](requirements.txt):
  - `scikit-learn==1.5.2`
  - `xgboost==2.1.2`
  - `tldextract==5.1.2` (configured with bundled PSL snapshot; offline only)
  - `shap==0.46.0`
  - `streamlit==1.40.1`
  - `plotly==5.24.1`
  - `pandas==2.2.3`
  - `numpy==2.1.3`
  - `pyarrow==18.0.0`
  - `scipy==1.14.1`
  - `pyyaml==6.0.2`
  - `pytest==8.3.3`

---

## 4. Installation & Setup

Open PowerShell in the project root:

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install pinned requirements
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify dependency integrity:
```powershell
pip check
```

---

## 5. Running the Test Suite

Execute the automated test suite covering feature extraction, firewall guards, model pipelines, SHAP explanations, and prediction modules:

```powershell
# Run full pytest suite (75 unit tests)
.\.venv\Scripts\pytest -v

# Or use the test wrapper script
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
```

---

## 6. Launching the Local Research Dashboard

The dashboard provides an interactive, multi-page visualization of all saved research artifacts, model evaluations, degradation curves, feature drift metrics, and real-time URL risk analysis.

Under decision **D6 (Option A)**, the dashboard is configured for **local-only deployment** on `localhost`:

```powershell
# Launch Streamlit dashboard
streamlit run app/main.py

# Or run via launcher script
powershell -ExecutionPolicy Bypass -File scripts\run_stage8.ps1
```
Navigate your browser to `http://localhost:8501`.

---

## 7. Repository Directory Structure

```text
phishing-url-detection/
├── AGENTS.md                  # Project rules, protocol definitions, and constraints
├── README.md                  # Project documentation (this file)
├── requirements.txt           # Pinned dependency list
├── config/                    # YAML configuration files
│   ├── data.yaml              # Dataset repository IDs, commit hashes, and licenses
│   ├── protocol.yaml          # Frozen split dates, ratios, and random seeds
│   ├── features.yaml          # Extracted URL feature schema and definitions
│   └── models.yaml            # Model hyperparameter search grids and D5 rules
├── app/                       # Multi-page Streamlit Dashboard
│   ├── main.py                # Dashboard entry point and shared caching loaders
│   └── pages/
│       ├── 1_Overview.py          # Project overview, research question, summary
│       ├── 2_URL_Analyzer.py      # Real-time URL risk scoring & SHAP explanation
│       ├── 3_Model_Evaluation.py  # 6-model comparison across internal and shifted sets
│       ├── 4_Generalization.py    # E1 vs E2 vs E3 degradation & monthly decay curves
│       ├── 5_Feature_Stability.py # Permutation importance, drift (PSI/KS), error analysis
│       └── 6_Methodology.py       # Datasets, feature definitions, splits, and caveats
├── docs/                      # Research documentation & stage reports
│   ├── DECISIONS.md           # Immutable log of user decisions (D1–D6)
│   ├── feature_definitions.md # Mathematical definitions of all 28 URL features
│   ├── protocol.md            # Experimental protocol and firewall documentation
│   ├── stage1_data_audit_report.md
│   └── stage6_analysis_report.md
├── models/                    # Saved scikit-learn & XGBoost pipeline binaries (.joblib)
├── results/                   # All empirical research deliverables
│   ├── frozen/                # Frozen decision thresholds & selection manifests
│   ├── figures/               # Interactive Plotly HTML/JSON charts
│   └── tables/                # Saved metrics, degradation matrices, drift tables (.csv/.json)
├── scripts/                   # Reproducibility runners for each stage
├── src/                       # Production Python library
│   ├── canonicalization.py    # URL string normalization & scheme stripping (D1)
│   ├── feature_extraction.py  # Deterministic 28-feature URL extractor
│   ├── preprocessing.py       # Missing-value imputation & scikit-learn Pipelines
│   ├── split_manager.py       # Domain-grouped and chronological split generators
│   ├── train_models.py        # 5-candidate CV grid tuning with budget constraints
│   ├── evaluate_models.py     # Multi-metric evaluation and threshold selection (D3)
│   ├── feature_stability.py   # Permutation importance and Spearman rank analysis
│   ├── drift.py               # Population Stability Index (PSI) and KS-test engine
│   ├── explain.py             # SHAP TreeExplainer integration & plain-language reasons
│   └── predict.py             # Standalone URL prediction pipeline
└── tests/                     # Comprehensive pytest unit and firewall tests
```

---

## 8. Saved Research Deliverables & Artifact Locations

All evaluation metrics, degradation tables, and visual figures in the dashboard and reports are loaded directly from saved artifacts:

- **Headline Test Metrics (All Models & Settings):** [`results/tables/stage5_all_test_metrics.csv`](results/tables/stage5_all_test_metrics.csv)
- **Degradation Matrix:** [`results/tables/stage6_degradation_matrix.csv`](results/tables/stage6_degradation_matrix.csv)
- **Monthly Temporal Decay:** [`results/tables/stage6_monthly_decay.csv`](results/tables/stage6_monthly_decay.csv)
- **Covariate Drift (PSI & KS):** [`results/tables/stage6_drift_psi_ks.csv`](results/tables/stage6_drift_psi_ks.csv)
- **Cross-Source Dev Sanity Checks:** [`results/tables/stage9_cross_source_dev_sanity.csv`](results/tables/stage9_cross_source_dev_sanity.csv)
- **SHAP Background Sample (Tracked):** [`results/tables/shap_background_sample.csv`](results/tables/shap_background_sample.csv) (300 rows × 28 derived features; provides reproducible background for local TreeExplainer and full dashboard explainability in clean checkouts)
- **Final Model Selection & Thresholds:** [`results/frozen/final_model_selection.json`](results/frozen/final_model_selection.json) (`0.394522` threshold for XGBoost)
- **Frozen Model Binaries:** [`models/e2_xgboost.joblib`](models/e2_xgboost.joblib), [`models/e1_xgboost.joblib`](models/e1_xgboost.joblib), etc.

---

## 9. Data Exclusions & Full Pipeline Reproduction

### Excluded from Git (`.gitignore`)
In accordance with repository size limits and dataset redistribution rules, large binary data artifacts are excluded from Git:
- `data/raw/` (Raw downloaded Parquet/CSV files)
- `data/processed/` (Cleaned parquet files and held-out test splits `held_out_*.parquet`)
- `data/processed/features/` (Precomputed `.parquet` feature matrices)
- `*.parquet` (Local Parquet binary files; lightweight derived tables like `shap_background_sample.csv` are tracked in CSV format)
- `.venv/` (Local virtual environment)


### Pipeline Reproduction Commands
To rerun any stage from raw data (requires downloading datasets into `data/raw/`):

```powershell
# Stage 1: Data audit & integrity checks
powershell -ExecutionPolicy Bypass -File scripts\run_stage1.ps1

# Stage 2: Data canonicalization, deduplication, and split creation
python scripts\run_stage2_pipeline.py

# Stage 3: Deterministic feature extraction
python scripts\precompute_features.py

# Stage 4: E1 internal baseline training & hyperparameter search
python scripts\run_stage4_baselines.py

# Stage 5: E2 temporal & E3 cross-source evaluation
python scripts\run_stage5_pipeline.py

# Stage 6: Degradation, decay, stability, and drift analysis
python scripts\run_stage6_analysis.py

# Stage 7: SHAP explainability calibration & sample generation
python scripts\run_stage7_explainability.py
```

---

## 10. Data Sources, Provenance & Licenses

| Source | Identifier / Provider | Pinned Commit / Version | License | Fields Extracted |
|---|---|---|---|---|
| **Source A: PhreshPhish** | Hugging Face [`phreshphish/phreshphish`](https://huggingface.co/datasets/phreshphish/phreshphish) | `083a2d216f9a089060b2ebdf9a17fb865328e35a` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `url`, `label`, `date` (HTML column excluded) |
| **Source B: PhiUSIIL** | UCI Machine Learning Repository [Dataset ID 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | Version 1.0 (2024 snapshot) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `URL`, `label` (flipped from 0=phish to 1=phish) |

- **Label Convention:** The project standard is strictly **`1 = phishing`** and **`0 = legitimate`**. Source B's original UCI convention (1 = legitimate) was flipped during canonical preprocessing and verified across all manifests and sanity checks.
- **Licenses:** Both benchmark datasets are distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0).

---

## 11. Limitations & Caveats

1. **URL-String-Only Limitation:** The detector does not inspect HTML content, DOM elements, SSL certificates, DNS records, or WHOIS data. Sophisticated phishing on legitimate compromised domains or clean lexical paths cannot be detected.
2. **Cross-Source Transferability:** Lightweight URL detectors are highly sensitive to dataset collection methodology. Models trained on one platform exhibit severe false-positive or ranking failure on different data sources.
3. **E3b / E2 Population Overlap:** The E3b test set shares ~99.99% overlap with the E2 test set; E3b is a cross-dataset transfer test under combined shift, not an independent temporal evaluation.
4. **December 2025 Evaluation:** Due to zero phishing URLs in Source A during December 2025, PR-AUC and ROC-AUC are undefined for that individual monthly window.
5. **Isolation Forest:** Gated anomaly extension was excluded to preserve the frozen supervised evaluation scope.

---

## License

- **Code:** [MIT License](LICENSE)
- **Data & Documentation:** CC BY 4.0 (attribution to dataset publishers).
