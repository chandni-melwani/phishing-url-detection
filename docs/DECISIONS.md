# Decision Log

All decisions made by the user are recorded here in chronological order.
Past entries are **never edited**.

| Date | Stage | Question | Options | User's Answer |
|------|-------|----------|---------|---------------|
| 2026-10-24 | 0 | D7 – Hardware and storage constraints | A) Data inside repo on C: (188 GB free); B) Different drive; C) Stream without saving to disk | A) Data stored inside `data/` in the repo on C: drive. RAM: 16 GB installed, ≈3.1 GB free at rest. GPU: Intel Iris Xe + NVIDIA GeForce (model TBC). XGBoost defaults to CPU; GPU not enabled without further approval. |
| 2026-10-24 | 1 | D1 – URL scheme and `www` handling | A) Strip scheme and `www.` during canonicalization for core lexical features, keep HTTPS/www indicators for ablation on `B_dev`; B) Retain in core features; C) Discard completely | A) Strip URL schemes and the `www.` prefix during canonicalization for core lexical features. Preserve HTTPS and `www` indicators separately for an ablation study on `B_dev` during Stage 2. |
| 2026-10-24 | 1 | D2 – Temporal split boundaries and E1 fractions | A) E1 70/15/15 domain-grouped; E2 Train 2024-07..2025-03, Val 2025-04..2025-08, Test 2025-09..2025-12; B) Balanced-only temporal | A) Adopt proposed E1 domain-grouped 70/15/15 split and E2 chronological windows: Train July 2024–March 2025; Validation April–August 2025; Test September–December 2025. |
| 2026-10-24 | 2 | D3 – Validation decision threshold rule | A) Maximize F1 score on validation set; B) Fixed FPR target; C) Default 0.50 | A) Select the classification threshold by maximizing F1 on the designated validation set. For cross-source experiments, select the threshold on the source-side validation set and carry it unchanged to the target-source test set. Freeze and record each threshold before test evaluation. |
| 2026-10-24 | 2 | D4 – KNN subsample budget and inclusion | A) Stratified 10% subsample of training data with fixed seed; B) Full training set; C) Drop KNN | A) Evaluate KNN using a stratified 10% subsample of the training data with a fixed random seed. Evaluate on the full designated validation and test sets, and record runtime and memory usage where measurable. |
| 2026-10-24 | 4 | D5 – Final model selection rule | A) Highest PR-AUC on `e2_val`, with 0.005 PR-AUC tie-breaking by lower p95 inference latency, then smaller serialized model size; B) Multi-validation index; C) High-security low-FPR rule | A) Select the final model using the highest PR-AUC (`average_precision`) on `e2_val`. Models within 0.005 PR-AUC of the maximum are considered tied. Among tied models, prefer lower measured p95 per-URL inference latency, then smaller serialized model size. Freeze this selection rule before training. Apply it after E2 validation results are available but **before opening any held-out test data**. |
| 2026-10-25 | 8 | D6 – Dashboard deployment target | A) Local-only deployment (localhost); B) Streamlit Community Cloud | A) Run the dashboard on localhost only. Do not deploy to Streamlit Community Cloud or expose the application publicly. |



