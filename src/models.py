"""Model builders, evaluation metrics, runtime timing, and serialized size helpers."""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.config import RANDOM_STATE


def safe_expm1(log_price_predictions: np.ndarray) -> np.ndarray:
    """Invert log1p predictions safely with bounds to prevent float overflow."""
    clipped_logs = np.clip(log_price_predictions, np.log1p(50_000.0), np.log1p(20_000_000.0))
    return np.expm1(clipped_logs)


def create_linear_regression_model(use_log_target: bool = True) -> Any:
    """Create OLS Linear Regression (optionally wrapped with log1p target stabilization)."""
    ols_regressor = LinearRegression()
    if use_log_target:
        return TransformedTargetRegressor(
            regressor=ols_regressor,
            func=np.log1p,
            inverse_func=safe_expm1,
        )
    return ols_regressor


def compute_regression_metrics(actual_prices: np.ndarray, predicted_prices: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 for regression."""
    mae = float(mean_absolute_error(actual_prices, predicted_prices))
    mse = float(mean_squared_error(actual_prices, predicted_prices))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(actual_prices, predicted_prices))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def compute_classification_metrics(
    actual_labels: np.ndarray,
    predicted_probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, Specificity, ROC-AUC, and Confusion Matrix counts."""
    predicted_labels = (predicted_probabilities >= threshold).astype(int)
    confusion_mat = confusion_matrix(actual_labels, predicted_labels, labels=[0, 1])
    true_neg, false_pos, false_neg, true_pos = confusion_mat.ravel()
    specificity = float(true_neg / (true_neg + false_pos)) if (true_neg + false_pos) > 0 else 0.0

    return {
        "Accuracy": float(accuracy_score(actual_labels, predicted_labels)),
        "Precision": float(precision_score(actual_labels, predicted_labels, zero_division=0)),
        "Recall": float(recall_score(actual_labels, predicted_labels, zero_division=0)),
        "F1": float(f1_score(actual_labels, predicted_labels, zero_division=0)),
        "Specificity": specificity,
        "ROC_AUC": float(roc_auc_score(actual_labels, predicted_probabilities)),
        "TN": int(true_neg),
        "FP": int(false_pos),
        "FN": int(false_neg),
        "TP": int(true_pos),
        "threshold": float(threshold),
    }


def compute_clustering_metrics(feature_matrix: np.ndarray, cluster_labels: np.ndarray) -> dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz scores."""
    unique_clusters = np.unique(cluster_labels)
    if len(unique_clusters) < 2:
        return {"Silhouette": -1.0, "DaviesBouldin": 999.0, "CalinskiHarabasz": 0.0}

    return {
        "Silhouette": float(silhouette_score(feature_matrix, cluster_labels)),
        "DaviesBouldin": float(davies_bouldin_score(feature_matrix, cluster_labels)),
        "CalinskiHarabasz": float(calinski_harabasz_score(feature_matrix, cluster_labels)),
    }


def measure_model_size_kb(trained_pipeline: Any) -> float:
    """Measure serialized model size on disk in kilobytes."""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as temp_file:
        temp_path = temp_file.name
    try:
        joblib.dump(trained_pipeline, temp_path, compress=3)
        return round(os.path.getsize(temp_path) / 1024.0, 2)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def benchmark_supervised_model(
    model_name: str,
    model_pipeline: Pipeline,
    train_features: pd.DataFrame,
    train_target: np.ndarray,
    test_features: pd.DataFrame,
    test_target: np.ndarray,
    stratify_labels: np.ndarray,
    task: str,
    cv_folds: int = 5,
) -> tuple[Pipeline, dict[str, Any], np.ndarray, np.ndarray | None]:
    """
    Evaluate a supervised pipeline via 5-fold CV on training data and final scoring on test data,
    recording training duration, inference latency, and saved model size.
    """
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    if task == "regression":
        scoring_metrics = {
            "neg_mae": "neg_mean_absolute_error",
            "neg_rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }
        cv_results = cross_validate(
            model_pipeline,
            train_features,
            train_target,
            cv=cv_splitter.split(train_features, stratify_labels),
            scoring=scoring_metrics,
            n_jobs=-1,
        )
        cv_summary = {
            "CV_MAE": float(-np.mean(cv_results["test_neg_mae"])),
            "CV_RMSE": float(-np.mean(cv_results["test_neg_rmse"])),
            "CV_R2": float(np.mean(cv_results["test_r2"])),
        }
    else:
        scoring_metrics = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }
        cv_results = cross_validate(
            model_pipeline,
            train_features,
            train_target,
            cv=cv_splitter.split(train_features, stratify_labels),
            scoring=scoring_metrics,
            n_jobs=-1,
        )
        cv_summary = {
            "CV_Accuracy": float(np.mean(cv_results["test_accuracy"])),
            "CV_Precision": float(np.mean(cv_results["test_precision"])),
            "CV_Recall": float(np.mean(cv_results["test_recall"])),
            "CV_F1": float(np.mean(cv_results["test_f1"])),
            "CV_ROC_AUC": float(np.mean(cv_results["test_roc_auc"])),
        }

    fitted_pipeline = clone(model_pipeline)
    train_start_time = time.perf_counter()
    fitted_pipeline.fit(train_features, train_target)
    train_duration_sec = round(time.perf_counter() - train_start_time, 3)

    infer_start_time = time.perf_counter()
    if task == "regression":
        test_predictions = fitted_pipeline.predict(test_features)
        test_probabilities = None
        inference_ms = round((time.perf_counter() - infer_start_time) * 1000.0, 2)
        test_metrics = compute_regression_metrics(test_target, test_predictions)
    else:
        test_probabilities = fitted_pipeline.predict_proba(test_features)[:, 1]
        test_predictions = (test_probabilities >= 0.5).astype(int)
        inference_ms = round((time.perf_counter() - infer_start_time) * 1000.0, 2)
        test_metrics = compute_classification_metrics(test_target, test_probabilities, threshold=0.5)

    model_size_kb = measure_model_size_kb(fitted_pipeline)
    model_summary = {
        "Model": model_name,
        "Task": task,
        **cv_summary,
        **{f"Test_{metric_name}": metric_val for metric_name, metric_val in test_metrics.items()},
        "Train_Time_s": train_duration_sec,
        "Inference_Time_ms": inference_ms,
        "Model_Size_KB": model_size_kb,
    }
    return fitted_pipeline, model_summary, test_predictions, test_probabilities
