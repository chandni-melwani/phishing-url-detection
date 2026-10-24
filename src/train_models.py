"""
train_models.py
===============
Trains all six supervised models for a given experiment (Stage 4).

Models:
- Logistic Regression  (requires feature scaling)
- LinearSVC            (requires feature scaling; score via decision_function)
- KNN                  (requires feature scaling; 10% stratified subsample per D4)
- Decision Tree        (unscaled)
- Random Forest        (unscaled)
- XGBoost              (unscaled; histogram-based on CPU)

Rules:
- Equal-budget hyperparameter search uses 3-fold Stratified CV on the training
  portion only, with average_precision (PR-AUC) as the sole selection metric.
- Validation data is strictly excluded from hyperparameter tuning.
- Scalers and encoders are fitted on training data only inside scikit-learn Pipelines.
- Fixed random seed (42) from config/models.yaml.
- Bounded parallelism (cv_n_jobs, model_n_jobs) to enforce the 4 GB RAM budget.
- Isolation Forest is a gated extension (AGENTS.md §5); not trained here.
- Trained pipelines are saved to models/ as joblib files.
"""

from __future__ import annotations

import gc
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

# Silence loky core-count warning by setting bounded core count
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def load_models_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load model configuration from config/models.yaml."""
    if config_path is None:
        config_path = Path("config/models.yaml")
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Model config not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_pipeline(
    model_name: str,
    params: dict[str, Any],
    config: dict[str, Any],
    feature_names: list[str] | None = None,
) -> Pipeline:
    """Construct a scikit-learn Pipeline for the given model family and hyperparameters.

    Parameters
    ----------
    model_name:
        One of 'logistic_regression', 'linear_svm', 'knn', 'decision_tree',
        'random_forest', 'xgboost'.
    params:
        Dictionary of hyperparameters for the base estimator.
    config:
        Parsed models.yaml configuration.
    feature_names:
        Optional list of feature column names to configure ColumnTransformer.

    Returns
    -------
    Pipeline
        Configured pipeline with ColumnTransformer for tld_category and numerical scaling.
    """
    seed = int(config.get("random_seed", 42))
    model_spec = config.get("models", {}).get(model_name, {})
    requires_scaling = model_spec.get("requires_scaling", False)
    model_n_jobs = int(config.get("model_n_jobs", 4))

    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            solver=model_spec.get("solver", "lbfgs"),
            penalty=model_spec.get("penalty", "l2"),
            max_iter=int(model_spec.get("max_iter", 1000)),
            random_state=seed,
            **params,
        )
    elif model_name == "linear_svm":
        estimator = LinearSVC(
            loss=model_spec.get("loss", "squared_hinge"),
            penalty=model_spec.get("penalty", "l2"),
            dual=model_spec.get("dual", "auto"),
            max_iter=int(model_spec.get("max_iter", 2000)),
            random_state=seed,
            **params,
        )
    elif model_name == "knn":
        estimator = KNeighborsClassifier(
            algorithm=model_spec.get("algorithm", "kd_tree"),
            weights=model_spec.get("weights", "distance"),
            n_jobs=model_n_jobs,
            **params,
        )
    elif model_name == "decision_tree":
        estimator = DecisionTreeClassifier(
            criterion=model_spec.get("criterion", "gini"),
            random_state=seed,
            **params,
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(model_spec.get("n_estimators", 100)),
            criterion=model_spec.get("criterion", "gini"),
            random_state=seed,
            n_jobs=model_n_jobs,
            **params,
        )
    elif model_name == "xgboost":
        estimator = XGBClassifier(
            n_estimators=int(model_spec.get("n_estimators", 100)),
            tree_method=model_spec.get("tree_method", "hist"),
            device=model_spec.get("device", "cpu"),
            eval_metric=model_spec.get("eval_metric", "logloss"),
            random_state=seed,
            n_jobs=model_n_jobs,
            **params,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # Build ColumnTransformer using make_column_selector for robust dtype-based dispatch
    transformers = []
    if requires_scaling:
        transformers.append(("num", StandardScaler(), make_column_selector(dtype_exclude=object)))
    else:
        transformers.append(("num", "passthrough", make_column_selector(dtype_exclude=object)))

    transformers.append((
        "cat",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        make_column_selector(dtype_include=object),
    ))

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator),
    ])



def get_candidate_configurations(
    model_name: str,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract exactly five candidate configurations for the given model family."""
    model_spec = config.get("models", {}).get(model_name, {})
    if "candidate_configs" in model_spec:
        configs = model_spec["candidate_configs"]
    elif "candidate_param_grid" in model_spec:
        grid = model_spec["candidate_param_grid"]
        # Expand single-key param grid
        param_name, values = next(iter(grid.items()))
        configs = [{param_name: v} for v in values]
    else:
        raise ValueError(f"No candidate configurations found for model: {model_name}")

    if len(configs) != 5:
        raise ValueError(
            f"Expected exactly 5 candidate configurations for {model_name}, found {len(configs)}"
        )
    return configs


def tune_and_train_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Perform equal-budget 3-fold CV tuning and fit the optimal configuration.

    Parameters
    ----------
    model_name:
        Model family identifier.
    X_train:
        Full training feature matrix.
    y_train:
        Full training binary labels.
    config:
        Parsed models.yaml configuration.

    Returns
    -------
    dict
        Fitted pipeline, best parameters, CV results, train time, peak memory, train rows.
    """
    seed = int(config.get("random_seed", 42))
    cv_folds = int(config.get("cv_folds", 3))
    cv_scoring = config.get("cv_scoring_metric", "average_precision")
    cv_n_jobs = int(config.get("cv_n_jobs", 4))
    model_spec = config.get("models", {}).get(model_name, {})

    # Check for KNN subsampling (approved Decision D4 Option A)
    if model_name == "knn":
        subsample_frac = float(model_spec.get("subsample_train_frac", 0.10))
        subsample_seed = int(model_spec.get("subsample_seed", 42))
        X_effective, _, y_effective, _ = train_test_split(
            X_train,
            y_train,
            train_size=subsample_frac,
            stratify=y_train,
            random_state=subsample_seed,
        )
    else:
        X_effective = X_train
        y_effective = y_train

    candidates = get_candidate_configurations(model_name, config)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    print(f"\n--- Tuning {model_name} (Training rows: {len(X_effective):,}) ---")
    cv_results = []
    best_candidate = None
    best_cv_score = -1.0

    for idx, params in enumerate(candidates, 1):
        pipe = build_pipeline(model_name, params, config)
        t_start = time.time()
        scores = cross_val_score(
            pipe,
            X_effective,
            y_effective,
            cv=cv,
            scoring=cv_scoring,
            n_jobs=cv_n_jobs,
        )
        elapsed = time.time() - t_start
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))

        cv_results.append({
            "candidate_index": idx,
            "params": params,
            "mean_cv_pr_auc": round(mean_score, 6),
            "std_cv_pr_auc": round(std_score, 6),
            "fold_scores": [round(float(s), 6) for s in scores],
            "tuning_time_seconds": round(elapsed, 2),
        })
        print(f"  Candidate {idx}/5 {params} -> PR-AUC: {mean_score:.4f} (+/- {std_score:.4f}) [{elapsed:.1f}s]")

        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_candidate = params

    print(f"  Selected: {best_candidate} (CV PR-AUC: {best_cv_score:.4f})")

    # Refit winning pipeline on full effective training partition with memory tracking
    gc.collect()
    tracemalloc.start()
    t_refit_start = time.time()

    final_pipeline = build_pipeline(model_name, best_candidate, config)
    final_pipeline.fit(X_effective, y_effective)

    refit_elapsed = time.time() - t_refit_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    print(f"  Fitted on full training set in {refit_elapsed:.2f}s (Peak RAM: {peak_mb:.1f} MB)")

    return {
        "model_name": model_name,
        "pipeline": final_pipeline,
        "best_params": best_candidate,
        "best_cv_pr_auc": round(best_cv_score, 6),
        "cv_results": cv_results,
        "train_time_seconds": round(refit_elapsed, 2),
        "peak_memory_mb": round(peak_mb, 2),
        "train_rows": len(X_effective),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    models_dir: Path,
    experiment_id: str = "e1",
) -> dict[str, Any]:
    """Train all six supervised models and save them to disk.

    Parameters
    ----------
    X_train:
        Feature matrix for the training set (numeric features only).
    y_train:
        Binary labels (1 = phishing) for the training set.
    config:
        Model configuration loaded from config/models.yaml.
    models_dir:
        Directory to save fitted Pipeline objects.
    experiment_id:
        Short identifier (e.g. 'e1', 'e2') used in saved filenames.

    Returns
    -------
    dict
        Model name -> tuning and training metadata (with fitted Pipeline).
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    order = [
        "logistic_regression",
        "linear_svm",
        "knn",
        "decision_tree",
        "random_forest",
        "xgboost",
    ]

    results: dict[str, Any] = {}
    total_t0 = time.time()

    for model_name in order:
        if model_name not in config.get("models", {}):
            continue
        model_result = tune_and_train_model(model_name, X_train, y_train, config)

        # Serialize trained pipeline to models/
        model_filename = f"{experiment_id}_{model_name}.joblib"
        model_path = models_dir / model_filename
        joblib.dump(model_result["pipeline"], model_path, compress=3)
        file_size_bytes = model_path.stat().st_size

        model_result["model_file"] = model_filename
        model_result["model_path"] = str(model_path)
        model_result["file_size_bytes"] = file_size_bytes
        results[model_name] = model_result

    total_time = time.time() - total_t0
    print(f"\nAll 6 models trained and serialized in {total_time:.2f} seconds.")
    return results


def measure_knn_cost(
    X_sample: pd.DataFrame,
    y_sample: pd.Series,
    config: dict[str, Any],
    n_queries: int = 1000,
) -> dict[str, float]:
    """Measure KNN training and inference cost on a subsample."""
    seed = int(config.get("random_seed", 42))
    knn_spec = config.get("models", {}).get("knn", {})
    model_n_jobs = int(config.get("model_n_jobs", 4))

    pipe = build_pipeline(
        "knn",
        {"n_neighbors": 5},
        config,
        feature_names=list(X_sample.columns),
    )

    t0 = time.time()
    pipe.fit(X_sample, y_sample)
    train_time_s = time.time() - t0

    # Inference latency on n_queries random single samples
    np.random.seed(seed)
    indices = np.random.choice(len(X_sample), size=min(n_queries, len(X_sample)), replace=False)
    latencies = []
    for idx in indices:
        row = X_sample.iloc[[idx]]
        t_query = time.perf_counter()
        pipe.predict_proba(row)
        latencies.append((time.perf_counter() - t_query) * 1000.0)

    return {
        "subsample_size": float(len(X_sample)),
        "train_time_s": round(train_time_s, 4),
        "inference_latency_median_ms": round(float(np.median(latencies)), 4),
        "inference_latency_p95_ms": round(float(np.percentile(latencies, 95)), 4),
    }

