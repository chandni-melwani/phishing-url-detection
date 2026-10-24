"""
src package for phishing URL detection.

Modules
-------
data_loader        : Load raw datasets (Stage 1 audit only).
data_validation    : Data quality and audit reports (Stage 1).
preprocessing      : URL canonicalization and cleaning (Stage 2).
split_manager      : Train/val/test split creation (Stage 2).
feature_extraction : Deterministic URL-string feature extractor (Stage 3).
train_models       : Model training pipeline (Stage 4).
evaluate_models    : Metrics and threshold selection (Stages 4-5).
feature_stability  : Permutation importance and overlap analysis (Stage 6).
drift              : PSI and KS drift analysis (Stage 6).
explain            : Per-prediction SHAP / linear explanations (Stage 7).
predict            : Single-URL scoring entry point (Stage 8).
"""
