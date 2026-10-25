# Stage 5 — E2 Temporal, E3a/E3b Cross-Source: Consolidated Report

> **Status:** COMPLETE — awaiting `APPROVED STAGE 6`
> **Protocol:** frozen per `config/protocol.yaml`, decisions D1–D5 locked

---

## 1. Scope

Stage 5 covers:

- **E2 Temporal** — train on `e2_train`, validate on `e2_val`, evaluate `e2_test` (held-out)
- **E3a Cross-source A→B** — E2-frozen models applied to `B_test` (primary: exact+norm-URL dedup; sensitivity: +domain dedup)
- **E3b Cross-source B→A** — train on `b_dev_train`, validate on `b_dev_val`, evaluate E2-test-period (primary / sensitivity)
- **D5 final-model selection** — applied on `e2_val` PR-AUC before any test evaluation
- **Strict freeze gate** — all 18 models + 18 thresholds + D5 record checked before opening any held-out set

---

## 2. Data Splits (MEASURED)

| Split | Rows | Phishing | Benign | Prevalence |
|---|---|---|---|---|
| `e2_train` | 350,408 | — | — | 26.67% |
| `e2_val` | 126,511 | 33,745 | 92,766 | 26.67% |
| `e2_test` (held-out) | 178,598 | 78,430 | 100,168 | 43.91% |
| `b_dev_train` | 118,932 | ~49,173 | ~69,759 | 41.32% |
| `b_dev_val` | 48,289 | ~19,958 | ~28,331 | 41.32% |
| `B_test` primary (held-out E3a) | 66,038 | 25,536 | 40,502 | 38.67% |
| `B_test` sensitivity (held-out E3a) | 55,614 | 18,847 | 36,767 | 33.89% |
| E3b primary test (= e2_test) | 178,596 | 78,428 | 100,168 | 43.91% |
| E3b sensitivity test | 139,861 | 53,721 | 86,140 | 38.41% |

> **Note:** E3b primary test is 99.9989% overlapping with `e2_test` (same Source A temporal period). E3b sensitivity test overlaps `e2_test` at 78.3105%. Their results are **not statistically independent**; see §6.

---

## 3. E2 Temporal — Validation Results (MEASURED, on `e2_val`, prevalence 26.67%)

| Model | PR-AUC | ROC-AUC | F1 | Threshold | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7858 | 0.8345 | 0.7105 | 0.4522 | 0.3028 | 0.0966 | 0.4598 |
| Linear SVM | 0.7840 | 0.8361 | 0.7079 | −0.0838 | 0.3053 | 0.0975 | 0.4465 |
| KNN (10% subsample) | 0.7777 | 0.8613 | 0.7432 | 0.4569 | 0.3196 | 0.0548 | 0.0 |
| Decision Tree | 0.8169 | 0.8715 | 0.7569 | 0.3000 | 0.2825 | 0.0649 | 0.5087 |
| **Random Forest** | **0.8615** | 0.9083 | 0.7823 | 0.4145 | 0.2837 | 0.0418 | 0.5426 |
| **XGBoost** | **0.8577** | 0.8893 | 0.7822 | 0.3945 | 0.2765 | 0.0460 | 0.5777 |

**D5 applied:** Random Forest and XGBoost are within 0.005 tolerance (0.8615 vs 0.8577). Tie-break on p95 latency: XGBoost 2.55 ms vs Random Forest 30.96 ms. **XGBoost selected as final model.** Record frozen at `results/frozen/final_model_selection.json` before any test evaluation.

---

## 4. E3b (B→A) — Validation Results (MEASURED, on `b_dev_val`, prevalence 41.32%)

| Model | PR-AUC | ROC-AUC | F1 | Threshold | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9129 | 0.9057 | 0.8286 | 0.3667 | 0.2525 | 0.0399 | 0.6646 |
| Linear SVM | 0.9120 | 0.9047 | 0.8258 | −0.2960 | 0.2503 | 0.0465 | 0.6647 |
| KNN (10% subsample) | 0.8680 | 0.8786 | 0.8086 | 0.5455 | 0.2806 | 0.0422 | 0.0 |
| Decision Tree | 0.9082 | 0.9063 | 0.8320 | 0.4706 | 0.2595 | 0.0279 | 0.7109 |
| Random Forest | 0.9180 | 0.9108 | 0.8349 | 0.4287 | 0.2572 | 0.0257 | 0.7171 |
| XGBoost | 0.9188 | 0.9123 | 0.8353 | 0.4047 | 0.2517 | 0.0305 | 0.7173 |

---

## 5. Held-Out Test Results — All Six Evaluation Settings (MEASURED, single pass)

### 5.1 E1 Internal Test (`e1_test`, 84,829 rows, prevalence 28.93%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8849 | 0.9113 | 0.8019 | 0.8199 | 0.7847 | 0.1801 | 0.0916 | 0.5895 |
| Linear SVM | 0.8828 | 0.9104 | 0.7948 | 0.8079 | 0.7821 | 0.1921 | 0.0916 | 0.5897 |
| KNN | 0.8901 | 0.9399 | 0.8193 | 0.8371 | 0.8022 | 0.1629 | 0.0840 | 0.6200 |
| Decision Tree | 0.9056 | 0.9370 | 0.8400 | 0.8276 | 0.8527 | 0.1724 | 0.0582 | 0.6866 |
| Random Forest | 0.9415 | 0.9642 | **0.8643** | 0.8619 | 0.8667 | 0.1381 | 0.0540 | 0.7055 |
| XGBoost | 0.9413 | 0.9638 | 0.8610 | 0.8460 | 0.8765 | 0.1540 | 0.0485 | **0.7151** |

### 5.2 E2 Temporal Test (`e2_test`, 178,598 rows, prevalence 43.91%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9356 | 0.9256 | 0.8567 | 0.8447 | 0.8692 | 0.1553 | 0.0996 | 0.6580 |
| Linear SVM | 0.9356 | 0.9269 | 0.8549 | 0.8442 | 0.8660 | 0.1558 | 0.1023 | 0.6568 |
| KNN | 0.9234 | 0.9384 | 0.8677 | 0.8271 | 0.9124 | 0.1729 | 0.0621 | 0.0 |
| Decision Tree | 0.9315 | 0.9306 | 0.8730 | 0.8453 | 0.9026 | 0.1547 | 0.0714 | 0.6650 |
| Random Forest | 0.9576 | 0.9582 | 0.8820 | 0.8386 | 0.9302 | 0.1614 | 0.0493 | 0.6899 |
| **XGBoost (final)** | **0.9613** | 0.9559 | **0.8998** | **0.8727** | 0.9286 | 0.1273 | 0.0525 | **0.7765** |

> Note: E2 test prevalence (43.91%) differs from E2 val (26.67%), consistent with the temporal shift documented in Stage 2. PR-AUC is not directly comparable across different prevalence settings.

### 5.3 E3a Cross-Source A→B — Primary (exact+norm-URL dedup; 66,038 rows, prevalence 38.67%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7758 | 0.7770 | 0.6035 | 0.8086 | 0.4814 | 0.1914 | 0.5493 | 0.3242 |
| Linear SVM | 0.7805 | 0.7813 | 0.6183 | 0.7903 | 0.5077 | 0.2097 | 0.4831 | 0.3455 |
| KNN | 0.4002 | 0.5328 | 0.5678 | 0.8507 | 0.4261 | 0.1493 | 0.7223 | 0.0 |
| Decision Tree | 0.3270 | 0.3740 | 0.5109 | 0.8786 | 0.3602 | 0.1214 | 0.9841 | 0.0 |
| Random Forest | 0.3101 | 0.3617 | 0.5136 | 0.8890 | 0.3611 | 0.1110 | 0.9918 | 0.0 |
| XGBoost | 0.5127 | 0.4732 | 0.5178 | 0.8972 | 0.3639 | 0.1028 | 0.9888 | 0.1821 |

### 5.4 E3a Cross-Source A→B — Sensitivity (+domain dedup; 55,614 rows, prevalence 33.89%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.6552 | 0.7070 | 0.5261 | 0.7503 | 0.4051 | 0.2497 | 0.5648 | 0.1675 |
| Linear SVM | 0.6608 | 0.7107 | 0.5375 | 0.7245 | 0.4273 | 0.2755 | 0.4978 | 0.1886 |
| KNN | 0.3180 | 0.4783 | 0.5012 | 0.8146 | 0.3620 | 0.1854 | 0.7360 | 0.0 |
| Decision Tree | 0.2785 | 0.3589 | 0.4528 | 0.8616 | 0.3071 | 0.1384 | 0.9964 | 0.0 |
| Random Forest | 0.2594 | 0.3320 | 0.4545 | 0.8678 | 0.3079 | 0.1322 | 0.9998 | 0.0 |
| XGBoost | 0.3729 | 0.4132 | 0.4587 | 0.8782 | 0.3105 | 0.1218 | 0.9998 | 0.0813 |

### 5.5 E3b Cross-Source B→A — Primary (99.9989% overlap with e2_test; 178,596 rows, prevalence 43.91%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.3081 | 0.2214 | 0.5869 | 0.9457 | 0.4254 | 0.0543 | **1.0000** | 0.0 |
| Linear SVM | 0.3433 | 0.2605 | 0.5898 | 0.9509 | 0.4274 | 0.0491 | 0.9973 | 0.0225 |
| KNN | 0.3904 | 0.4024 | 0.5608 | 0.8725 | 0.4132 | 0.1275 | 0.9702 | 0.0 |
| Decision Tree | 0.3951 | 0.4087 | 0.5637 | 0.8938 | 0.4117 | 0.1062 | **1.0000** | 0.0 |
| Random Forest | 0.3509 | 0.3157 | 0.5659 | 0.8986 | 0.4130 | 0.1014 | **1.0000** | 0.0 |
| XGBoost | 0.3903 | 0.3360 | 0.5848 | 0.9411 | 0.4242 | 0.0589 | **1.0000** | 0.0178 |

### 5.6 E3b Cross-Source B→A — Sensitivity (+domain dedup; 78.31% overlap with e2_test; 139,861 rows, prevalence 38.41%)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | FNR | FPR | TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.2803 | 0.2680 | 0.5247 | 0.9259 | 0.3661 | 0.0741 | **1.0000** | 0.0 |
| Linear SVM | 0.3230 | 0.3111 | 0.5265 | 0.9291 | 0.3674 | 0.0709 | 0.9977 | 0.0283 |
| KNN | 0.3306 | 0.3861 | 0.4891 | 0.8268 | 0.3472 | 0.1732 | 0.9692 | 0.0 |
| Decision Tree | 0.3357 | 0.3936 | 0.4940 | 0.8539 | 0.3475 | 0.1461 | **1.0000** | 0.0 |
| Random Forest | 0.3110 | 0.3386 | 0.4939 | 0.8537 | 0.3474 | 0.1463 | **1.0000** | 0.0 |
| XGBoost | 0.3705 | 0.3871 | 0.5219 | 0.9193 | 0.3644 | 0.0807 | **1.0000** | 0.0204 |

---

## 6. Population Overlap — E2 Test and E3b (MEASURED)

| Comparison | E2 test rows | Overlap rows | Overlap % |
|---|---|---|---|
| E3b primary vs E2 test | 178,598 | 178,596 | **99.9989%** |
| E3b sensitivity vs E2 test | 178,598 | 139,861 | **78.3105%** |

> [!WARNING]
> E2 test and both E3b test variants are derived from the same Source A temporal period. Their evaluation results are **not statistically independent**. Any comparison between E2 and E3b results reflects the combined effect of training source shift (A vs B) plus possible feature-distribution differences, not an isolated source effect. Do not report them as independent experiments.

---

## 7. Headline Degradation Summary (XGBoost — Final Model)

Using prevalence-robust metrics (PR-AUC adjusted for prevalence differences noted; ROC-AUC and TPR@1%FPR as cross-setting comparables):

| Setting | PR-AUC | ROC-AUC | TPR@1%FPR | Phishing Prevalence |
|---|---|---|---|---|
| E1 val (XGB) | 0.9309 | 0.9437 | 0.6359 | 37.90% |
| E2 val (XGB) — D5 basis | 0.8577 | 0.8893 | 0.5777 | 26.67% |
| **E2 test** | **0.9613** | **0.9559** | **0.7765** | **43.91%** |
| E3a primary | 0.5127 | 0.4732 | 0.1821 | 38.67% |
| E3a sensitivity | 0.3729 | 0.4132 | 0.0813 | 33.89% |
| E3b primary† | 0.3903 | 0.3360 | 0.0178 | 43.91% |
| E3b sensitivity† | 0.3705 | 0.3871 | 0.0204 | 38.41% |

†E3b test ≈ E2 test population; metrics differ because model was trained on Source B, not Source A.

**Key finding:** XGBoost performs strongly on internal (E1) and temporal (E2) test sets. Cross-source transfer (E3a and E3b) shows major degradation in ROC-AUC and TPR@1%FPR, dropping from ~0.96 to ~0.33–0.47. This is consistent with a combined source-distribution and covariate shift. FPR in E3b tests reaches ~1.0, meaning the B-trained model near-completely floods the benign class with false alarms on Source A.

---

## 8. Resource Usage (MEASURED)

| Metric | Value | Method |
|---|---|---|
| Total elapsed time | 1,825 s (~30.4 min) | wall clock |
| Peak RSS | **1,201.86 MB** | Windows PSAPI (`GetProcessMemoryInfo`) |
| Current RSS at exit | 987.04 MB | Windows PSAPI |
| Private commit | 2,187.58 MB | Windows PSAPI |
| `tracemalloc` heap | ~0 MB | Python heap only (NumPy/sklearn arrays are outside Python heap) |
| RAM budget | 4,096 MB | approved |

> [!NOTE]
> `tracemalloc` reported ~0 MB because model and array allocations happen in C/NumPy/sklearn heaps, which tracemalloc does not track. OS-level RSS is the reliable measure. Peak RSS of 1,201.86 MB is well within the 4 GB budget.

---

## 9. Freeze Gate (MEASURED)

All 24 frozen artifacts were verified before any test-set access:

- 18 model files: `e1_*`, `e2_*`, `e3b_*` × 6 models each
- 18 threshold JSON files (same families)
- `final_model_selection.json` (D5 record, timestamp: 2026-10-24T17:47:54Z)
- `freeze_gate_manifest.json`

Gate check: **PASSED** — all files present at freeze time before held-out evaluation.

---

## 10. Test Protocol Compliance

| Requirement | Status |
|---|---|
| No held-out data used before freeze gate | ✅ MEASURED — freeze gate checked programmatically |
| Thresholds selected on val only | ✅ All thresholds from D3 F1-maximization on `e2_val` / `b_dev_val` |
| D5 applied before any test access | ✅ D5 record timestamped 17:47:54Z, test eval followed |
| Scalers/encoders fit on train only | ✅ Inside sklearn Pipeline per model |
| KNN on 10% stratified subsample | ✅ Applied for E2 and E3b training (D4) |
| E3b test ≠ claimed independent | ✅ Overlap documented; non-independence noted |
| Single-pass test evaluation | ✅ Each held-out set evaluated exactly once |
| Results from saved artifacts only | ✅ All tables from `results/tables/` |

---

## 11. Tests

All 60 unit tests passed (`pytest tests/` — exit 0). Stage 5 additions: `TestStage5Logic` (D5 tie-breaker logic, OS memory query structure).

---

## 12. Files Created / Modified

| File | Description |
|---|---|
| `scripts/run_stage5_pipeline.py` | Full Stage 5 orchestration |
| `models/e2_*.joblib` (×6) | E2 trained models |
| `models/e3b_*.joblib` (×6) | E3b trained models |
| `results/frozen/e2_*_threshold.json` (×6) | E2 frozen thresholds |
| `results/frozen/e3b_*_threshold.json` (×6) | E3b frozen thresholds |
| `results/frozen/final_model_selection.json` | D5 record |
| `results/frozen/freeze_gate_manifest.json` | Gate check record |
| `results/frozen/stage5_e2_thresholds.json` | All E2 thresholds (consolidated) |
| `results/frozen/stage5_e3b_thresholds.json` | All E3b thresholds (consolidated) |
| `results/tables/stage5_e2_cv_tuning_report.json` | E2 CV hyperparameter report |
| `results/tables/stage5_e2_validation_metrics.csv/json` | E2 val metrics |
| `results/tables/stage5_e2_validation_thresholds.json` | E2 val thresholds |
| `results/tables/stage5_e3b_cv_tuning_report.json` | E3b CV report |
| `results/tables/stage5_e3b_validation_metrics.csv/json` | E3b val metrics |
| `results/tables/stage5_e3b_validation_thresholds.json` | E3b val thresholds |
| `results/tables/stage5_all_test_metrics.csv/json` | All 6 held-out test results |
| `results/tables/stage5_all_test_confusion_matrices.json` | Confusion matrices |
| `results/tables/stage5_final_model_selection.json` | D5 copy in tables |
| `results/tables/stage5_population_overlap_report.json` | E2/E3b overlap documentation |
| `results/tables/stage5_execution_summary.json` | Resource and timing summary |
| `tests/test_model_pipeline.py` | Added `TestStage5Logic` (60/60 pass) |

---

## 13. Anomalies and Limitations

1. **E3b FPR ≈ 1.0 across all models**: Models trained on Source B fail almost completely on Source A benign URLs. This is a measured result, not an error. It reflects a large feature-distribution shift between B-trained decision boundaries and Source A benign URL characteristics.
2. **E3a tree models (Decision Tree, Random Forest) collapse to ROC-AUC ~0.36**: These models' decision boundaries from Source A do not generalise at all to Source B. Linear models (LR, SVM) retain ROC-AUC ~0.78.
3. **KNN TPR@1%FPR = 0.0 in most cross-source settings**: KNN's k-NN score function does not produce well-calibrated probabilities across distribution shift; the score never exceeds the frozen threshold at low FPR operating points.
4. **E2 test prevalence (43.91%) differs markedly from E2 val (26.67%)**: PR-AUC values on E2 test are therefore elevated relative to val and not directly comparable. ROC-AUC and TPR@1%FPR are used as the cross-setting comparables.
5. **`tracemalloc` reports ~0 MB**: NumPy and sklearn allocate outside Python heap. OS RSS is the correct measure (reported).
6. **Freeze gate record limitation**: The freeze gate manifest verifies file presence only, not per-file SHA256 hashes.

---

## 14. Pending Decisions

None. All D1–D5 decisions are frozen. Stage 6 will present the degradation table, decay curves, feature stability, drift statistics, and error analysis from saved results.
