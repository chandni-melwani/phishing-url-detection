# AGENTS.md — Phishing URL Detection (University Course Project)

Project title: **Cross-Source and Temporal Generalization of Lightweight Machine Learning for Phishing URL Detection**

This file is a binding contract. Read it fully at the start of every session and re-read the relevant section before each stage.

---

## 0. Your role

You are an implementation assistant, not the project owner. The research design below is **frozen**. The owner (the user) is a university student who will present this to a professor, so every decision must be explainable in a viva.

Your job is to implement the plan exactly, one stage at a time, and to **stop and ask** whenever the plan does not fully answer a question.

## 1. Operating rules (non-negotiable)

### 1.1 Ask-first protocol
You MUST stop and ask the user before doing any of the following. Do not proceed on your own assumption, even if one option looks obviously better.
- Choosing between two or more reasonable options the plan does not decide (a split boundary, a threshold rule, a library, a subsample size, a hyperparameter range).
- Changing, adding, removing, or reordering anything in sections 2-8.
- Handling an unexpected data problem (missing columns, a different schema, label conflicts, corrupt rows, odd dates).
- Downloading anything large (more than 500 MB), installing a package not in the approved dependency list, or running a job expected to take more than 15 minutes.
- Deleting or overwriting any existing file, or running any git command that rewrites history or pushes.
- Anything that touches a held-out test set before the model and threshold for that experiment are frozen.
  - *Predeclared Data-Integrity Audits Exception:* To fulfill the Stage 1 dataset audit requirements, non-modeling, read-only data-integrity checks are permitted across raw benchmark data (including PhreshPhish's pre-existing published test split and all of Source B for cross-source overlap). These permitted checks are strictly restricted to: metadata inventories, date-parsing/monotonicity checks, null/empty checks, overall class prevalence, aggregate temporal summaries (monthly total row counts, phishing counts, benign counts, and monthly class prevalence across all of Source A), unconditional URL-length quantiles, non-ASCII character counts, punycode domain counts across all of Source A, exact and normalized-URL duplicate detection, label-conflict identification, and PSL registered-domain grouping/overlap analysis. These surface character and length statistics are data-quality summaries only; under no circumstances may they be conditioned on labels across candidate test data, nor may they or any held-out test rows be used for model metrics, feature-label association tests, shortcut checks, scheme/www class-prevalence diagnostics, feature selection, model training, or threshold tuning.

Ask in this format, then wait:
```
DECISION NEEDED: <one-line title>
Context: <what you found, with numbers>
Options: A) ... B) ... (C) ...
Recommendation: <your pick and why, in 1-2 sentences>
Impact: <what each option changes in results or the report>
```
Ask one decision at a time unless several are tightly linked.

### 1.2 Stage gates
- Work on **one stage at a time** (section 10). At the end of a stage, produce the listed deliverables, summarize them, and **stop**.
- Do not start the next stage until the user replies exactly: `APPROVED STAGE <n>`.
- Never train any model before Stage 4. Never read a held-out test split before Stage 5.
  - *Clarification on Diagnostic Data Access:* The prohibition on reading held-out test data forbids evaluating model performance, fitting scalers/encoders, tuning hyperparameters, or running feature-label diagnostics (such as shortcut checks or scheme/www class distributions) on future test splits. The predeclared, read-only data-integrity checks explicitly authorized in Section 1.1 (including aggregate temporal summaries and publisher-split provenance checks) are permitted during Stage 1 solely to evaluate dataset quality, leakage, and protocol feasibility. Experimental test splits created in Stage 2 for E1, E2, E3a, and E3b remain strictly sealed against all model evaluation until Stage 5.

### 1.3 No fabricated results
- Every number, table, or chart in any report, README, or website must be produced by code from saved artifacts in `results/`.
- Never write placeholder metrics, illustrative numbers, or "expected" results anywhere. If a result is missing, say so.
- If an experiment fails or looks suspicious (for example, scores near 100%), report it plainly and ask. Do not tune the protocol to make results look better.

### 1.4 Decision log
Maintain `docs/DECISIONS.md`. For every decision the user makes, append: date, stage, the question, the options, the user's answer. Never edit past entries.

### 1.5 Safety
- Treat all URLs as inert strings. **Never** open, fetch, resolve (DNS), screenshot, or render any URL from the datasets or entered by a user.
- Respect dataset licenses and cite them in the README.

### 1.6 Working style
- Planning mode: write a short implementation plan before each stage and wait for approval when anything is ambiguous.
- Keep changes small and testable. Run tests after each module. Report what you ran and what the output was.
- If you are unsure whether something needs a decision, treat it as needing one and ask.

### 1.7 Standing approvals
Pre-approved when inside the project folder and the approved stage plan:
- Creating or editing files listed in the approved stage plan.
- Read-only commands for listing, reading files and inspecting git status/diff/log.
- Creating `.venv`; installing exactly `requirements.txt`; `pip check`; `compileall`; and pytest.
- Read-only requests to Hugging Face and the official UCI site for the specified datasets, limited to metadata and the explicitly approved small feasibility test.

Do not treat this section as authorization for full dataset acquisition or full scans. A separate explicit user approval is always required before downloading, scanning or saving full datasets.

Still require user approval for changing dependency pins, accessing other network hosts, deleting or overwriting files, git commit/push, and any command or job outside the stated conditions. Ask before any download exceeding 500 MB or any job expected to take more than 15 minutes. Never exceed the measured or estimated resource limits without asking.

### 1.8 Reporting and verification contract
At the end of every phase and stage, report:
1. Commands run, exit codes and key outputs, including row counts, sizes, checksums, timings and peak memory where measurable.
2. Files created or changed, with `git diff --stat`.
3. Each required deliverable and its status/path.
4. What was not run or could not be verified.
5. Anomalies and limitations.
6. Pending decisions, batched using the required DECISION NEEDED format with a recommendation.

Label claims as MEASURED or ESTIMATED. Never present estimates as measurements. Do not ask to reconfirm decisions already made.

---

## 2. Research question and datasets (frozen)

**Question:** Does a lightweight, URL-only phishing detector that performs well on a conventional split still work on later URLs and on URLs from a different source?

**Positive class = phishing = 1 in all code, tables, and plots.**

| | Source A: PhreshPhish | Source B: PhiUSIIL |
|---|---|---|
| Where | Hugging Face `phreshphish/phreshphish` | UCI dataset id 967 (also Mendeley Data) |
| License | CC BY 4.0 | CC BY 4.0 |
| Use fields | `url`, `label`, `date` only | `URL` and label only |
| Role | Internal (E1) and temporal (E2) evaluation | Independent source for cross-source (E3) |
| Label convention | confirm in audit | **1 = legitimate, 0 = phishing; must be flipped** |
| Time information | per-row `date` | none per row (mostly 2023); cannot support a temporal test |

Rules:
- Load **only** the URL, label and date columns from A. Do **not** download or retain the HTML column. Incidental transfer of HTML-column bytes through footer/metadata reads is acceptable if it is MEASURED, <= 1 MB per shard, and nothing from the HTML column is decoded, cached, or saved. Projected reads must request only url/label/date column chunks.
- Pin the exact dataset revision (commit hash) of A and the version of B in `config/data.yaml` and the README. Never use a moving `main`.
- Do not use any pre-computed features from either dataset. Extract all features from the URL string with our own code.
- PhishTank is NOT a data source (new registrations are closed).
- Do not assume A's official train/test split is chronological or leakage-free. Verify it in Stage 1 and report.
  - Audit protocol: (1) First inspect published papers and dataset card documentation. (2) Conduct read-only metadata and integrity checks comparing the published split column against `date`, raw `url`, normalized URL, and PSL `registered_domain` to assess whether the published test set has chronological inversion, exact/normalized URL leakage, label contradictions, or domain contamination from its train set.
  - Boundary rule: Zero feature-label correlations, shortcut checks, feature selection, or model evaluations may use published test rows.

## 3. Frozen evaluation protocol

### 3.1 Canonicalization and cleaning (applied to both sources)
- Normalize URLs consistently (lowercase host, trim whitespace, handle missing scheme, remove fragments).
- **Scheme and `www` artifact check (mandatory in Stage 1):** in A, some URLs include a scheme and some do not. Measure, per source and per class, the share with scheme, `https`, and `www`. Do not extract scheme-dependent features until the user decides how to handle them (see section 11, D1).
- Remove exact duplicates and normalized-URL duplicates. Report counts removed per source and class.
- Registered domain = parsed with the Public Suffix List via `tldextract` configured to use its bundled snapshot with no network access. Never split hostnames on the last dot.
- Keep `source_id`, `date`, `registered_domain` as metadata. **Never** feed them to a model.

### 3.2 Experiments
| Exp | Data | Rule | Question |
|---|---|---|---|
| E1 Internal | A | Domain-grouped split by registered domain, stratified by label, ~70/15/15 train/val/test | Unseen-domain generalization in one source |
| E2 Temporal | A | Chronological: oldest = train, next = validation, newest = test, boundaries at month edges. Remove exact and near-duplicates across periods. **Do not** remove domains that appear in several periods | Degradation over collection time |
| E3a Cross-source A→B | Train on A's E2 train period, validate on A's E2 validation period, test on Source B held-out test split (B_test) after overlap removal | Transfer to a new source under strict test isolation |
| E3b Cross-source B→A | Train on Source B development train split (B_dev_train), validate on B_dev_val, test on A's E2 test period | Transfer in the reverse direction |

Notes:
- Exact boundaries (months, fractions) are proposed by you after the Stage 1 temporal report and **approved by the user**, then frozen in `config/protocol.yaml`.
- Source B Partitioning & Firewall:
  - Source B is partitioned in Stage 2 into a development partition (`B_dev`, target ~70% of domain groups) and a strictly held-out test partition (`B_test`, target ~30% of domain groups) using registered-domain grouping stratified by label with fixed random seed 42. Actual row counts, domain counts, and class balance will be reported upon creation in Stage 2.
  - `B_test` serves exclusively as the held-out evaluation set for E3a. To preserve strict test-set isolation, `B_test` is firewalled from all feature-label analyses, shortcut checks, scheme/www diagnostics, feature-distribution summaries, hyperparameter tuning, threshold selection, and model selection.
  - In Stage 1 (prior to splitting), Source B is accessed strictly for official repository metadata inspection and the explicitly permitted cross-source data-integrity checks (exact/normalized URL overlap, label conflicts, and registered-domain intersections against Source A). Source B shortcut checks, scheme/www analysis, and feature-distribution summaries are strictly deferred to Stage 2 and run exclusively on `B_dev`.
  - `B_dev` is used for E3b development and is partitioned in Stage 2 by domain grouping into `B_dev_train` (~70% of `B_dev`) and `B_dev_val` (~30% of `B_dev`).
- E3 primary variant removes exact and normalized-URL duplicates between train and test sources. A **sensitivity variant** also removes registered-domain overlap. Report both, clearly labelled.
- Report E3 as "cross-dataset transfer under combined shift" (source and time are partly confounded). Never claim it isolates the source effect.
- Optional stricter variant (E2b, domain-disjoint temporal) only if the user requests it.

### 3.3 Model and threshold selection
- **Model and Threshold Selection:** Selection uses validation data only. For each experiment, the model, hyperparameters, and decision threshold must be frozen and recorded in `results/frozen/` before any experimental test-set evaluation begins, including within Stage 5.
- **Predeclared Data-Integrity Audit Exception:** Before model freezing, only the narrow, read-only data-integrity audits explicitly authorized in Section 1.1 and constrained by Sections 1.2 and 2 are permitted on held-out data. These audits are limited to the stated purposes of dataset quality, leakage detection, temporal coverage, and publisher-split provenance. They must not be used for model metrics, feature-label diagnostics, shortcut analysis on held-out rows, feature selection, hyperparameter tuning, threshold selection, or model selection.
- Threshold rule: pick the threshold on the validation set by the rule the user approves (see section 11, D3). Freeze it before running any E2/E3 test.
- Fit scalers, encoders, and any statistics on training data only, inside scikit-learn Pipelines.
- Fixed random seed (`config`) for every stochastic step. Record library versions.

### 3.4 Metrics
Always report together: Precision, Recall, F1, PR-AUC, ROC-AUC, False-Negative Rate, False-Positive Rate, confusion matrix, **and TPR at 1% FPR**.
- Also report the phishing prevalence (share of positives) of every evaluation set next to its PR-AUC, because PR-AUC is not comparable across sets with different prevalence. TPR at 1% FPR and ROC-AUC are the prevalence-robust headline metrics for cross-set comparison.
- Degradation = (internal metric − shifted metric), absolute and relative, per model.

## 4. Features (URL-only, deterministic, ~25-30)

No WHOIS, DNS, HTTP requests, page content, or any network call. The same function is used in training, evaluation, and the website.

- **Length:** URL, hostname, path, query lengths.
- **Host structure:** subdomain count, dot count, hyphen count (host and total), host is IP, punycode present, explicit port, TLD category (top-N TLDs plus "other"; N set in config), hostname entropy.
- **Characters:** counts of `@ ? = & % /`, digit count, digit ratio, letter ratio, longest digit run.
- **Structure:** path depth, query parameter count, double slash in path.
- **Patterns:** known URL shortener (list in config), suspicious keyword count (fixed list in config, e.g. login, verify, secure, account, update, signin, bank, confirm).
- Scheme-dependent features (HTTPS, `www`) are **excluded from the core set** until decision D1.
- Write `docs/feature_definitions.md` (name, formula, rationale) and unit tests including malformed URLs, IPs, punycode, very long URLs, missing scheme, and empty strings.

## 5. Models

| Track | Models |
|---|---|
| Supervised (core) | Logistic Regression, **linear** SVM (LinearSVC, score via decision function or calibration), KNN, Decision Tree, Random Forest, XGBoost |
| Anomaly (gated extension) | Isolation Forest |

- Same preprocessing rules and the same **modest and equal** hyperparameter search budget per model (random or grid search with cross-validation inside the training portion only). Ranges are proposed by you and approved by the user.
- Scale features for Logistic Regression, SVM, KNN. Not required for trees.
- KNN: measure training and inference cost on a subsample first. The user decides whether KNN runs on a stratified subsample (D4). KNN is excluded from the monthly decay curves.
- **Isolation Forest is a gated extension.** Build it only after Stages 4-6 are complete and approved. Train on **benign training URLs only**. Choose its threshold on validation data only. Evaluate with ranking metrics on its anomaly score plus thresholded metrics. Run it under the same E1, E2, E3 data. It is **never** used for final model selection or the demo. If it clearly beats a trivial baseline (PR-AUC well above prevalence), present it as a comparison section; if not, report it honestly in one short paragraph as a negative result. Both outcomes are acceptable.

## 6. Analysis (all produced from saved results)

1. Degradation table: model × (E1, E2, E3a, E3b) for the headline metrics.
2. Monthly decay curves (E2 windows) for the **top 3 supervised models by validation score**, selected before looking at the test windows.
3. Feature stability: permutation importance per setting, top-k overlap (Jaccard) and Spearman rank correlation across settings.
4. Drift: PSI and KS statistics for each feature between train and test sets, linked to degradation.
5. Error analysis: sample of missed phishing URLs and false alarms in E2 and E3, with common patterns.
6. Efficiency: model file size, training time, per-URL inference latency (median and p95).
7. Shortcut check: report how well a trivial model or a single feature separates classes.
   - In Stage 1, the shortcut check and feature diagnostics (e.g., scheme/www prevalence by class) are executed exclusively on `A_diag_subset`: first excluding any rows belonging to PhreshPhish's pre-existing published test split, then taking the chronologically oldest ~60% of remaining eligible observations (with deterministic tie-breaking on date and URL). If published split membership cannot be reliably identified, stop and ask before running these diagnostics. The candidate temporal test period and published test rows are firewalled from feature-label diagnostics.
   - The shortcut check for Source B is deferred to Stage 2, where it is executed exclusively on the `B_dev` partition after split creation. `B_test` is never subjected to shortcut analysis. If either dataset looks too easy, report and ask before continuing.

## 7. Explainability

- Final model chosen by predefined validation and stability criteria agreed with the user (D5), not by E1 score alone.
- Per-prediction explanation: SHAP for tree models, or coefficient × value for linear models. Show the top 3-5 contributing features with direction, mapped to plain-language reasons by templates in config.
- Wording must say the reasons describe what the model used, not proof a site is malicious.

## 8. Final website: "Phishing Detection & Research Dashboard"

Technology: **Python, Streamlit (multi-page), Plotly, scikit-learn.** Do not introduce React, a database, authentication, or a browser extension.

Rules:
- The site reads **saved artifacts** (`results/*.csv|json`, saved model, small background sample for SHAP). It never retrains and never needs the raw datasets.
- It never visits, fetches, or resolves a submitted URL.
- It always shows the disclaimer: URL-based ML risk assessment, not a guarantee a site is safe or malicious.
- Professional, consistent design: custom Streamlit theme (`.streamlit/config.toml`), consistent colour palette, clear typography, responsive layout, risk gauge, colour-coded indicators, readable charts with titles and units, downloadable result tables.

Pages:
1. **Overview** — objective, architecture diagram, datasets, selected model, key findings (from results only).
2. **URL Analyzer** — input box, prediction, score, extracted features, top 3-5 reasons.
3. **Model Evaluation** — six models: precision, recall, F1, PR-AUC, FNR, TPR@1%FPR, confusion matrices, latency.
4. **Generalization** — E1 vs E2 vs E3 comparison, degradation, monthly decay curves.
5. **Feature Stability & Drift** — importance charts, overlap, PSI/KS, missed-URL examples.
6. **Methodology & Data** — datasets, labels, features, splits, leakage controls, metrics, limitations.
7. **Isolation Forest** (only if built) — separate anomaly-detection comparison.

Ask the user (D6) before choosing deployment (local only vs Streamlit Community Cloud).

## 9. Repository layout and engineering standards

```
phishing-url-detection/
├── AGENTS.md
├── config/ (data.yaml, protocol.yaml, features.yaml, models.yaml)
├── data/ (raw/, processed/)          # not committed if large or license-restricted
├── docs/ (DECISIONS.md, feature_definitions.md, protocol.md)
├── src/ (data_loader, data_validation, preprocessing, feature_extraction,
│         split_manager, train_models, evaluate_models, feature_stability,
│         drift, explain, predict)
├── notebooks/ (EDA only; the pipeline itself is scripts)
├── models/   results/ (frozen/, tables/, figures/)
├── tests/    app/ (Streamlit pages)
├── requirements.txt (pinned)   README.md   Makefile or run scripts
```
- Reproducible: one command per stage, config-driven, seeds fixed, intermediate data cached as Parquet.
- Type hints and docstrings on public functions. Tests with `pytest`.
- README documents dataset sources, pinned versions, licenses, feature definitions, protocol, and the exact commands to reproduce every result.

## 10. Stages (stop at the end of each)

| # | Stage | Deliverables |
|---|---|---|
| 0 | Scaffold and environment | Repo layout, pinned dependencies (user approves list), configs, empty tests |
| 1 | Data audit (no modelling) | Dataset inventory (versions, licenses, fields, sizes); full data-integrity and quality report for A; aggregate temporal report for A (date range, monthly total counts, phishing/benign counts, monthly class balance across all rows); within-A leakage report (exact/normalized duplicates, label conflicts, domain group sizes, published split leakage); permitted cross-source leakage report (exact/normalized overlap, label conflicts, domain intersection between A and B); scheme/www artifact report on Source A eligible diagnostic subset (A_diag_subset); shortcut check on A_diag_subset; PhreshPhish Parquet feasibility measurement; proposed frozen protocol |
| 2 | Data preparation and splits | Cleaned Parquet files; split files for E1, E2, E3 (including B_dev ~70% and B_test ~30% domain split); B_dev data quality, scheme/www, and shortcut check report; protocol frozen in `config/protocol.yaml` |
| 3 | Feature extractor | Tested extractor, feature matrix, `docs/feature_definitions.md` |
| 4 | E1 baselines | Six supervised models, validation results, cost notes for KNN/SVM |
| 5 | E2 and E3 | Frozen models and thresholds, full test results for all settings |
| 6 | Analysis | Degradation, decay (top 3), stability, drift, error analysis, efficiency |
| 6b | Isolation Forest (gated) | Only after Stage 6 approval |
| 7 | Final model, explanations | Frozen final model by agreed criteria, saved pipeline, explanation module with tests |
| 8 | Website | Streamlit dashboard wired to saved artifacts |
| 9 | Finalization | README, tests passing, report figures and tables export, viva notes |

## 11. Decisions the user must make (ask when you reach them)

- **D1** How to handle scheme and `www` (strip before features, or keep as an ablation), after the Stage 1 artifact report.
- **D2** Exact E2 time boundaries and E1/E3 split fractions, after the temporal report.
- **D3** Threshold rule on validation (for example: maximize F1, or fixed recall target, or fixed FPR).
- **D4** KNN and SVM subsample sizes and whether KNN stays in all experiments.
- **D5** Final model selection criteria (weights for accuracy, stability across settings, latency).
- **D6** Website deployment target.
- **D7** Hardware and storage limits for downloads and caching (ask at Stage 0).

## 12. Limitations to state in the report (do not overclaim)

- Cross-source and temporal evaluation of phishing detectors is an active research area; this project is a careful, reproducible evaluation, not a new method.
- Source and time are partly confounded in A↔B transfer.
- Public datasets reflect their collection process; results may not match live traffic.
- URL-only features cannot detect everything; the tool is a risk indicator.
