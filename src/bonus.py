"""Optional Bonus Challenges: Explainable AI (SHAP), Auto Model Selection, Robustness Testing, Dynamic Threshold."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from src.models import compute_classification_metrics, compute_regression_metrics


def clean_feature_label(raw_feature_name: str) -> str:
    """Convert scikit-learn column transformer prefixes into readable names."""
    return (
        raw_feature_name.replace("num__", "")
        .replace("cat__", "")
        .replace("missingindicator_", "Missing:")
    )


def run_shap_explainability(
    reg_tree_pipeline: Pipeline,
    cls_logistic_pipeline: Pipeline,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Bonus 1: Global and local SHAP feature importance explanations."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Regression SHAP using exact TreeExplainer
    reg_preprocessor = reg_tree_pipeline.named_steps["prep"]
    reg_tree_model = reg_tree_pipeline.named_steps["model"]
    reg_feature_names = [
        clean_feature_label(name)
        for name in reg_preprocessor.named_steps["column_transformer"].get_feature_names_out()
    ]

    test_sample_df = test_features.iloc[:300].copy()
    test_reg_matrix = reg_preprocessor.transform(test_sample_df)

    reg_explainer = shap.TreeExplainer(reg_tree_model)
    reg_shap_values = reg_explainer.shap_values(test_reg_matrix)

    mean_abs_reg_shap = np.abs(reg_shap_values).mean(axis=0)
    top_reg_indices = np.argsort(mean_abs_reg_shap)[::-1][:15]
    global_reg_shap_df = pd.DataFrame({
        "Feature": [reg_feature_names[idx] for idx in top_reg_indices],
        "Mean_Abs_SHAP_AUD": np.round(mean_abs_reg_shap[top_reg_indices], 2),
    })
    global_reg_shap_df.to_csv(results_dir / "bonus_shap_global_regression.csv", index=False)

    # Classification SHAP using LinearExplainer on Logistic Regression
    cls_preprocessor = cls_logistic_pipeline.named_steps["prep"]
    cls_logistic_model = cls_logistic_pipeline.named_steps["model"]
    cls_feature_names = [
        clean_feature_label(name)
        for name in cls_preprocessor.named_steps["column_transformer"].get_feature_names_out()
    ]
    cls_background_matrix = cls_preprocessor.transform(
        train_features.sample(min(500, len(train_features)), random_state=RANDOM_STATE)
    )
    test_cls_matrix = cls_preprocessor.transform(test_sample_df)

    cls_explainer = shap.LinearExplainer(cls_logistic_model, cls_background_matrix)
    cls_shap_values = cls_explainer.shap_values(test_cls_matrix)

    mean_abs_cls_shap = np.abs(cls_shap_values).mean(axis=0)
    top_cls_indices = np.argsort(mean_abs_cls_shap)[::-1][:15]
    global_cls_shap_df = pd.DataFrame({
        "Feature": [cls_feature_names[idx] for idx in top_cls_indices],
        "Mean_Abs_SHAP_LogOdds": np.round(mean_abs_cls_shap[top_cls_indices], 4),
    })
    global_cls_shap_df.to_csv(results_dir / "bonus_shap_global_classification.csv", index=False)

    # Plot global SHAP charts
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    top_reg_plot = global_reg_shap_df.iloc[::-1]
    axes[0].barh(top_reg_plot["Feature"], top_reg_plot["Mean_Abs_SHAP_AUD"] / 1000.0, color="#2563eb")
    axes[0].set_title("SHAP Global Feature Importance (Regression, TreeExplainer)")
    axes[0].set_xlabel("Mean |SHAP| Impact on Price (Thousand AUD)")

    top_cls_plot = global_cls_shap_df.iloc[::-1]
    axes[1].barh(top_cls_plot["Feature"], top_cls_plot["Mean_Abs_SHAP_LogOdds"], color="#dc2626")
    axes[1].set_title("SHAP Global Feature Importance (Classification, LinearExplainer)")
    axes[1].set_xlabel("Mean |SHAP| Impact on Log-Odds (IsPremium)")
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus_shap_global.png", dpi=160)
    plt.close(fig)

    # Local explanation for sample #0
    sample_index = 0
    local_shap_values = reg_shap_values[sample_index]
    top_local_indices = np.argsort(np.abs(local_shap_values))[::-1][:10]
    local_shap_df = pd.DataFrame({
        "Feature": [reg_feature_names[idx] for idx in top_local_indices],
        "Feature_Value": np.round(test_reg_matrix[sample_index, top_local_indices], 3),
        "SHAP_Contribution_AUD": np.round(local_shap_values[top_local_indices], 2),
    })
    local_shap_df.to_csv(results_dir / "bonus_shap_local_sample.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    local_plot_df = local_shap_df.iloc[::-1]
    bar_colors = ["#dc2626" if val < 0 else "#16a34a" for val in local_plot_df["SHAP_Contribution_AUD"]]
    ax.barh(local_plot_df["Feature"], local_plot_df["SHAP_Contribution_AUD"] / 1000.0, color=bar_colors)
    ax.axvline(0, color="black", linewidth=1)
    base_value_aud = float(np.atleast_1d(reg_explainer.expected_value)[0])
    predicted_value_aud = base_value_aud + float(local_shap_values.sum())
    ax.set_title(f"Local SHAP Explanation (Sample #0 | Base: ${base_value_aud:,.0f} -> Pred: ${predicted_value_aud:,.0f})")
    ax.set_xlabel("SHAP Contribution to Predicted Price (Thousand AUD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus_shap_local.png", dpi=160)
    plt.close(fig)

    return {
        "global_reg_top": global_reg_shap_df.to_dict("records"),
        "global_cls_top": global_cls_shap_df.to_dict("records"),
        "local_sample_base_aud": round(base_value_aud, 2),
        "local_sample_pred_aud": round(predicted_value_aud, 2),
    }


def explain_single_record_shap(
    reg_tree_pipeline: Pipeline,
    single_record_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute live SHAP contributions for a single user-entered property."""
    preprocessor = reg_tree_pipeline.named_steps["prep"]
    tree_model = reg_tree_pipeline.named_steps["model"]
    feature_names = [
        clean_feature_label(name)
        for name in preprocessor.named_steps["column_transformer"].get_feature_names_out()
    ]
    feature_matrix = preprocessor.transform(single_record_df)
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(feature_matrix)[0]
    base_value_aud = float(np.atleast_1d(explainer.expected_value)[0])
    top_indices = np.argsort(np.abs(shap_values))[::-1][:top_n]
    contribution_df = pd.DataFrame({
        "Feature": [feature_names[idx] for idx in top_indices],
        "Contribution_AUD": np.round(shap_values[top_indices], 2),
    })
    return base_value_aud, contribution_df


def run_automatic_model_selection(
    regression_df: pd.DataFrame,
    classification_df: pd.DataFrame,
    clustering_df: pd.DataFrame,
    fitted_models: dict[str, dict[str, Pipeline]],
    kmeans_pipeline: Pipeline,
    kmeans_pca2d: Any,
    tuning_summary: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Bonus 2: Select and save winning models strictly from CV validation metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)

    best_reg_row = regression_df.sort_values("CV_RMSE", ascending=True).iloc[0]
    best_cls_row = classification_df.sort_values("CV_ROC_AUC", ascending=False).iloc[0]
    best_clust_row = clustering_df.sort_values("Silhouette", ascending=False).iloc[0]

    model_paths: dict[str, dict[str, str]] = {"regression": {}, "classification": {}, "clustering": {}}

    for model_name, trained_pipe in fitted_models["regression"].items():
        file_slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        save_path = models_dir / f"reg_{file_slug}.joblib"
        joblib.dump(trained_pipe, save_path, compress=3)
        model_paths["regression"][model_name] = str(save_path.relative_to(models_dir.parent))

    for model_name, trained_pipe in fitted_models["classification"].items():
        file_slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        save_path = models_dir / f"cls_{file_slug}.joblib"
        joblib.dump(trained_pipe, save_path, compress=3)
        model_paths["classification"][model_name] = str(save_path.relative_to(models_dir.parent))

    kmeans_save_path = models_dir / "cluster_kmeans_plus.joblib"
    pca_save_path = models_dir / "cluster_pca2d.joblib"
    joblib.dump(kmeans_pipeline, kmeans_save_path, compress=3)
    joblib.dump(kmeans_pca2d, pca_save_path, compress=3)
    model_paths["clustering"]["K-Means++"] = str(kmeans_save_path.relative_to(models_dir.parent))
    model_paths["clustering"]["PCA2D"] = str(pca_save_path.relative_to(models_dir.parent))

    best_reg_name = str(best_reg_row["Model"])
    best_cls_name = str(best_cls_row["Model"])
    joblib.dump(fitted_models["regression"][best_reg_name], models_dir / "best_regression_model.joblib", compress=3)
    joblib.dump(fitted_models["classification"][best_cls_name], models_dir / "best_classification_model.joblib", compress=3)

    registry = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_protocol": "5-Fold Stratified Cross-Validation on development split (80%); held-out test set untouched during selection.",
        "selected_models": {
            "regression": {
                "winner": best_reg_name,
                "criterion": "Lowest CV_RMSE",
                "CV_RMSE": float(best_reg_row["CV_RMSE"]),
                "CV_MAE": float(best_reg_row["CV_MAE"]),
                "CV_R2": float(best_reg_row["CV_R2"]),
                "Test_RMSE": float(best_reg_row["Test_RMSE"]),
                "Test_R2": float(best_reg_row["Test_R2"]),
            },
            "classification": {
                "winner": best_cls_name,
                "criterion": "Highest CV_ROC_AUC",
                "CV_ROC_AUC": float(best_cls_row["CV_ROC_AUC"]),
                "CV_F1": float(best_cls_row["CV_F1"]),
                "Test_ROC_AUC": float(best_cls_row["Test_ROC_AUC"]),
                "Test_F1": float(best_cls_row["Test_F1"]),
            },
            "clustering": {
                "best_benchmark_on_sample": str(best_clust_row["Algorithm"]),
                "deployable_out_of_sample_model": f"K-Means++ (k={tuning_summary['KMeans_selected_k']})",
                "criterion": "Highest Silhouette + Out-of-Sample Centroid Assignment Support",
                "Silhouette": float(best_clust_row["Silhouette"]),
            },
        },
        "model_paths": model_paths,
    }
    with open(models_dir / "model_registry.json", "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2)

    return registry


def run_robustness_testing(
    best_reg_pipeline: Pipeline,
    best_cls_pipeline: Pipeline,
    test_features: pd.DataFrame,
    test_prices: np.ndarray,
    test_is_premium: np.ndarray,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Bonus 3: Stress-test trained models at 10%, 25%, and 50% corruption severity."""
    rng = np.random.default_rng(RANDOM_STATE)
    stress_rows: list[dict[str, Any]] = []

    clean_reg_preds = best_reg_pipeline.predict(test_features)
    clean_cls_probs = best_cls_pipeline.predict_proba(test_features)[:, 1]
    clean_reg_metrics = compute_regression_metrics(test_prices, clean_reg_preds)
    clean_cls_metrics = compute_classification_metrics(test_is_premium, clean_cls_probs, threshold=0.5)

    stress_rows.append({
        "Perturbation": "Clean Baseline",
        "Severity_Pct": 0,
        "RMSE": round(clean_reg_metrics["RMSE"], 2),
        "MAE": round(clean_reg_metrics["MAE"], 2),
        "R2": round(clean_reg_metrics["R2"], 4),
        "ROC_AUC": round(clean_cls_metrics["ROC_AUC"], 4),
        "F1": round(clean_cls_metrics["F1"], 4),
    })

    optional_columns = [
        "Distance", "Bathroom", "Car", "Landsize",
        "BuildingArea", "YearBuilt", "Lattitude", "Longtitude", "CouncilArea",
    ]
    numeric_noise_columns = ["Distance", "Bathroom", "Car", "Landsize", "BuildingArea", "Propertycount"]
    column_stds = {col: float(test_features[col].dropna().std()) for col in numeric_noise_columns}

    for severity in [0.10, 0.25, 0.50]:
        # 1. Missing values injection
        missing_df = test_features.copy()
        for col in optional_columns:
            drop_mask = rng.random(len(missing_df)) < severity
            missing_df.loc[missing_df.index[drop_mask], col] = np.nan
        reg_m = compute_regression_metrics(test_prices, best_reg_pipeline.predict(missing_df))
        cls_m = compute_classification_metrics(test_is_premium, best_cls_pipeline.predict_proba(missing_df)[:, 1])
        stress_rows.append({
            "Perturbation": "Missing Values Injection",
            "Severity_Pct": int(severity * 100),
            "RMSE": round(reg_m["RMSE"], 2),
            "MAE": round(reg_m["MAE"], 2),
            "R2": round(reg_m["R2"], 4),
            "ROC_AUC": round(cls_m["ROC_AUC"], 4),
            "F1": round(cls_m["F1"], 4),
        })

        # 2. Gaussian numeric noise
        noisy_df = test_features.copy()
        for col in numeric_noise_columns:
            present_mask = noisy_df[col].notna().values
            gaussian_noise = rng.normal(0.0, severity * column_stds[col], size=len(noisy_df))
            noisy_df.loc[noisy_df.index[present_mask], col] = np.maximum(
                0.0, noisy_df.loc[noisy_df.index[present_mask], col] + gaussian_noise[present_mask]
            )
        reg_m = compute_regression_metrics(test_prices, best_reg_pipeline.predict(noisy_df))
        cls_m = compute_classification_metrics(test_is_premium, best_cls_pipeline.predict_proba(noisy_df)[:, 1])
        stress_rows.append({
            "Perturbation": "Gaussian Numeric Noise",
            "Severity_Pct": int(severity * 100),
            "RMSE": round(reg_m["RMSE"], 2),
            "MAE": round(reg_m["MAE"], 2),
            "R2": round(reg_m["R2"], 4),
            "ROC_AUC": round(cls_m["ROC_AUC"], 4),
            "F1": round(cls_m["F1"], 4),
        })

        # 3. Extreme outliers and unseen categories
        extreme_df = test_features.copy()
        corrupt_mask = rng.random(len(extreme_df)) < severity
        extreme_df.loc[extreme_df.index[corrupt_mask], "Landsize"] *= 12.0
        extreme_df.loc[extreme_df.index[corrupt_mask], "BuildingArea"] *= 8.0
        extreme_df.loc[extreme_df.index[corrupt_mask], "Suburb"] = "UNSEEN_SUBURB_TEST"
        extreme_df.loc[extreme_df.index[corrupt_mask], "SellerG"] = "UNSEEN_AGENCY_TEST"
        reg_m = compute_regression_metrics(test_prices, best_reg_pipeline.predict(extreme_df))
        cls_m = compute_classification_metrics(test_is_premium, best_cls_pipeline.predict_proba(extreme_df)[:, 1])
        stress_rows.append({
            "Perturbation": "Extreme Outliers & Unseen Categories",
            "Severity_Pct": int(severity * 100),
            "RMSE": round(reg_m["RMSE"], 2),
            "MAE": round(reg_m["MAE"], 2),
            "R2": round(reg_m["R2"], 4),
            "ROC_AUC": round(cls_m["ROC_AUC"], 4),
            "F1": round(cls_m["F1"], 4),
        })

    robustness_df = pd.DataFrame(stress_rows)
    robustness_df.to_csv(results_dir / "bonus_robustness.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    baseline_rmse = robustness_df.loc[robustness_df["Severity_Pct"] == 0, "RMSE"].values[0]
    baseline_auc = robustness_df.loc[robustness_df["Severity_Pct"] == 0, "ROC_AUC"].values[0]

    stress_types = ["Missing Values Injection", "Gaussian Numeric Noise", "Extreme Outliers & Unseen Categories"]
    for stress_name in stress_types:
        subset_df = robustness_df[robustness_df["Perturbation"] == stress_name]
        x_severities = [0] + subset_df["Severity_Pct"].tolist()
        y_rmses = [baseline_rmse / 1000.0] + (subset_df["RMSE"] / 1000.0).tolist()
        y_aucs = [baseline_auc] + subset_df["ROC_AUC"].tolist()
        axes[0].plot(x_severities, y_rmses, marker="o", linewidth=2, label=stress_name)
        axes[1].plot(x_severities, y_aucs, marker="s", linewidth=2, label=stress_name)

    axes[0].set_title("Robustness Stress Test: Regression RMSE Degradation")
    axes[0].set_xlabel("Corruption Severity (%)")
    axes[0].set_ylabel("Test RMSE (Thousand AUD)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Robustness Stress Test: Classification ROC-AUC Degradation")
    axes[1].set_xlabel("Corruption Severity (%)")
    axes[1].set_ylabel("Test ROC-AUC")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus_robustness.png", dpi=160)
    plt.close(fig)

    return robustness_df


def run_dynamic_threshold_analysis(
    test_is_premium: np.ndarray,
    predicted_probabilities: np.ndarray,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Bonus 4: Evaluate Precision, Recall, Specificity, and F1 across thresholds 0.10-0.90."""
    threshold_values = np.round(np.arange(0.10, 0.91, 0.05), 2)
    threshold_rows = [
        compute_classification_metrics(test_is_premium, predicted_probabilities, threshold=float(tau))
        for tau in threshold_values
    ]
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(results_dir / "bonus_threshold_sweep.csv", index=False)

    best_f1_row = threshold_df.loc[threshold_df["F1"].idxmax()]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(threshold_df["threshold"], threshold_df["Precision"], marker="o", label="Precision")
    ax.plot(threshold_df["threshold"], threshold_df["Recall"], marker="s", label="Recall (Sensitivity)")
    ax.plot(threshold_df["threshold"], threshold_df["Specificity"], marker="^", label="Specificity")
    ax.plot(threshold_df["threshold"], threshold_df["F1"], marker="D", linewidth=2.2, color="black", label="F1 Score")
    ax.axvline(
        best_f1_row["threshold"],
        color="crimson",
        linestyle="--",
        label=f"Best F1 Threshold = {best_f1_row['threshold']:.2f}",
    )
    ax.set_title("Dynamic Decision Threshold Tuning: Classification Trade-offs")
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("Score")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus_dynamic_threshold.png", dpi=160)
    plt.close(fig)

    return threshold_df
