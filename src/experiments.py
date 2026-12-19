"""Controlled experiments E01-E09, hyperparameter tuning, and clustering diagnostics."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from src.config import CV_FOLDS, FIGURES_DIR, RANDOM_STATE, RESULTS_DIR
from src.models import (
    benchmark_supervised_model,
    compute_clustering_metrics,
    create_linear_regression_model,
    measure_model_size_kb,
)
from src.preprocessing import (
    build_clustering_preprocessor,
    build_supervised_preprocessor,
    compute_iqr_outlier_bounds,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def evaluate_regression_cv(
    pipeline: Pipeline,
    features_df: pd.DataFrame,
    target_prices: np.ndarray,
    stratify_labels: np.ndarray,
    cv_folds: int = 3,
    n_jobs: int = -1,
) -> dict[str, float]:
    """Run stratified cross-validation for a regression pipeline."""
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    start_time = time.perf_counter()
    cv_results = cross_validate(
        pipeline,
        features_df,
        target_prices,
        cv=cv_splitter.split(features_df, stratify_labels),
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=n_jobs,
    )
    return {
        "CV_MAE": round(float(-np.mean(cv_results["test_mae"])), 2),
        "CV_RMSE": round(float(-np.mean(cv_results["test_rmse"])), 2),
        "CV_R2": round(float(np.mean(cv_results["test_r2"])), 4),
        "CV_Time_s": round(time.perf_counter() - start_time, 2),
    }


def evaluate_classification_cv(
    pipeline: Pipeline,
    features_df: pd.DataFrame,
    target_labels: np.ndarray,
    stratify_labels: np.ndarray,
    cv_folds: int = 3,
    n_jobs: int = -1,
) -> dict[str, float]:
    """Run stratified cross-validation for a classification pipeline."""
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    start_time = time.perf_counter()
    cv_results = cross_validate(
        pipeline,
        features_df,
        target_labels,
        cv=cv_splitter.split(features_df, stratify_labels),
        scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=n_jobs,
    )
    return {
        "CV_Accuracy": round(float(np.mean(cv_results["test_acc"])), 4),
        "CV_F1": round(float(np.mean(cv_results["test_f1"])), 4),
        "CV_ROC_AUC": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "CV_Time_s": round(time.perf_counter() - start_time, 2),
    }


def evaluate_e02_outlier_cv(
    features_df: pd.DataFrame,
    target_prices: np.ndarray,
    target_labels: np.ndarray,
    use_iqr_capping: bool,
    cv_folds: int = 3,
) -> dict[str, float]:
    """Evaluate E02 outlier experiment by fitting IQR bounds strictly inside each CV training fold."""
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    reg_maes, reg_rmses, reg_r2s = [], [], []
    cls_accs, cls_f1s, cls_aucs = [], [], []

    start_time = time.perf_counter()
    for train_idx, val_idx in cv_splitter.split(features_df, target_labels):
        fold_train_x = features_df.iloc[train_idx]
        fold_val_x = features_df.iloc[val_idx]
        fold_bounds = compute_iqr_outlier_bounds(fold_train_x) if use_iqr_capping else None

        reg_pipe = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=fold_bounds, scaling="standard", task="regression")),
            ("model", create_linear_regression_model(use_log_target=True)),
        ])
        reg_pipe.fit(fold_train_x, target_prices[train_idx])
        reg_preds = reg_pipe.predict(fold_val_x)
        reg_maes.append(mean_absolute_error(target_prices[val_idx], reg_preds))
        reg_rmses.append(np.sqrt(mean_squared_error(target_prices[val_idx], reg_preds)))
        reg_r2s.append(r2_score(target_prices[val_idx], reg_preds))

        cls_pipe = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=fold_bounds, scaling="standard", task="classification")),
            ("model", LogisticRegression(max_iter=800, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        cls_pipe.fit(fold_train_x, target_labels[train_idx])
        cls_probs = cls_pipe.predict_proba(fold_val_x)[:, 1]
        cls_preds = (cls_probs >= 0.5).astype(int)
        cls_accs.append(accuracy_score(target_labels[val_idx], cls_preds))
        cls_f1s.append(f1_score(target_labels[val_idx], cls_preds))
        cls_aucs.append(roc_auc_score(target_labels[val_idx], cls_probs))

    return {
        "CV_MAE": round(float(np.mean(reg_maes)), 2),
        "CV_RMSE": round(float(np.mean(reg_rmses)), 2),
        "CV_R2": round(float(np.mean(reg_r2s)), 4),
        "CV_Accuracy": round(float(np.mean(cls_accs)), 4),
        "CV_F1": round(float(np.mean(cls_f1s)), 4),
        "CV_ROC_AUC": round(float(np.mean(cls_aucs)), 4),
        "CV_Time_s": round(time.perf_counter() - start_time, 2),
    }


def run_controlled_experiments(
    train_features: pd.DataFrame,
    train_prices: np.ndarray,
    train_is_premium: np.ndarray,
    test_features: pd.DataFrame,
    test_prices: np.ndarray,
    test_is_premium: np.ndarray,
    train_full_df: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run controlled experiments E01-E09, hyperparameter tuning, model benchmarks, and clustering."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    stratify_labels = train_is_premium
    training_outlier_bounds = compute_iqr_outlier_bounds(train_features, iqr_multiplier=1.5)
    experiment_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # E01: Missing Values (simple vs median_indicator vs knn)
    # ------------------------------------------------------------------
    print("   [Exp] Running E01 (Missing Values)...", flush=True)
    e01_indices, _ = train_test_split(
        np.arange(len(train_features)),
        train_size=min(10000, len(train_features)),
        stratify=stratify_labels,
        random_state=RANDOM_STATE,
    )
    e01_features = train_features.iloc[e01_indices]
    e01_prices = train_prices[e01_indices]
    e01_labels = train_is_premium[e01_indices]

    for imputation_name in ["simple", "median_indicator", "knn"]:
        reg_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(imputation_strategy=imputation_name, outlier_bounds=training_outlier_bounds, scaling="standard", task="regression")),
            ("model", create_linear_regression_model(use_log_target=True)),
        ])
        cls_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(imputation_strategy=imputation_name, outlier_bounds=training_outlier_bounds, scaling="standard", task="classification")),
            ("model", LogisticRegression(max_iter=800, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        cv_jobs = 1 if imputation_name == "knn" else -1
        reg_scores = evaluate_regression_cv(reg_pipeline, e01_features, e01_prices, e01_labels, n_jobs=cv_jobs)
        cls_scores = evaluate_classification_cv(cls_pipeline, e01_features, e01_labels, e01_labels, n_jobs=cv_jobs)
        experiment_rows.append({"Experiment": "E01_Missing_Values", "Variant": imputation_name, **reg_scores, **cls_scores})

    # ------------------------------------------------------------------
    # E02: Outliers (Retain raw outliers vs 1.5x IQR capping)
    # ------------------------------------------------------------------
    for use_capping in [False, True]:
        variant_name = "IQR_Capping_1_5x" if use_capping else "Retain_All_Raw_Obs"
        e02_scores = evaluate_e02_outlier_cv(train_features, train_prices, train_is_premium, use_iqr_capping=use_capping)
        experiment_rows.append({"Experiment": "E02_Outliers", "Variant": variant_name, **e02_scores})

    # ------------------------------------------------------------------
    # E03: Scaling (none vs standard vs minmax)
    # ------------------------------------------------------------------
    for scaling_name in ["none", "standard", "minmax"]:
        reg_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling=scaling_name, task="regression")),
            ("model", create_linear_regression_model(use_log_target=True)),
        ])
        cls_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling=scaling_name, task="classification")),
            ("model", LogisticRegression(max_iter=800, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        reg_scores = evaluate_regression_cv(reg_pipeline, train_features, train_prices, stratify_labels)
        cls_scores = evaluate_classification_cv(cls_pipeline, train_features, train_is_premium, stratify_labels)
        experiment_rows.append({"Experiment": "E03_Scaling", "Variant": scaling_name, **reg_scores, **cls_scores})

    # ------------------------------------------------------------------
    # E04: Features (Original vs Engineered vs Engineered + SelectKBest)
    # ------------------------------------------------------------------
    feature_configs = [
        ("Original_Features_Only", False, None),
        ("Engineered_Features", True, None),
        ("Engineered_Plus_SelectK40", True, 40),
    ]
    for variant_name, use_engineering, k_selected in feature_configs:
        reg_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, use_feature_engineering=use_engineering, feature_selection_k=k_selected, scaling="standard", task="regression")),
            ("model", create_linear_regression_model(use_log_target=True)),
        ])
        cls_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, use_feature_engineering=use_engineering, feature_selection_k=k_selected, scaling="standard", task="classification")),
            ("model", LogisticRegression(max_iter=800, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        reg_scores = evaluate_regression_cv(reg_pipeline, train_features, train_prices, stratify_labels)
        cls_scores = evaluate_classification_cv(cls_pipeline, train_features, train_is_premium, stratify_labels)
        experiment_rows.append({"Experiment": "E04_Features", "Variant": variant_name, **reg_scores, **cls_scores})

    # ------------------------------------------------------------------
    # E05: PCA (No PCA vs PCA 95% variance vs PCA 25 components)
    # ------------------------------------------------------------------
    print("   [Exp] Running E05 (PCA) & E06 (Tuning)...", flush=True)
    pca_configs = [
        ("No_PCA", False, 0.95),
        ("PCA_95_Variance", True, 0.95),
        ("PCA_25_Components", True, 25),
    ]
    for variant_name, apply_pca, n_components in pca_configs:
        reg_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, use_pca=apply_pca, pca_components=n_components, scaling="standard", task="regression")),
            ("model", create_linear_regression_model(use_log_target=True)),
        ])
        cls_pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, use_pca=apply_pca, pca_components=n_components, scaling="standard", task="classification")),
            ("model", LogisticRegression(max_iter=800, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        reg_scores = evaluate_regression_cv(reg_pipeline, train_features, train_prices, stratify_labels)
        cls_scores = evaluate_classification_cv(cls_pipeline, train_features, train_is_premium, stratify_labels)
        experiment_rows.append({"Experiment": "E05_PCA", "Variant": variant_name, **reg_scores, **cls_scores})

    # ------------------------------------------------------------------
    # E06: Hyperparameter Tuning & Overfitting Study
    # ------------------------------------------------------------------
    cv5_splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    tree_preprocessor = build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="regression")
    train_tree_matrix = tree_preprocessor.fit_transform(train_features, train_prices)
    tree_feature_names = list(tree_preprocessor.named_steps["column_transformer"].get_feature_names_out())

    linear_cls_preprocessor = build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="standard", task="classification")
    train_cls_matrix = linear_cls_preprocessor.fit_transform(train_features, train_is_premium)

    # Decision tree depth vs overfitting study
    depth_study_rows = []
    for max_depth_val in [3, 5, 8, 10, 12, 16, 22, None]:
        tree_regressor = DecisionTreeRegressor(max_depth=max_depth_val, min_samples_leaf=10, random_state=RANDOM_STATE)
        reg_cv = cross_validate(
            tree_regressor,
            train_tree_matrix,
            train_prices,
            cv=cv5_splitter.split(train_tree_matrix, stratify_labels),
            scoring="r2",
            return_train_score=True,
            n_jobs=-1,
        )
        tree_classifier = DecisionTreeClassifier(max_depth=max_depth_val, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE)
        cls_cv = cross_validate(
            tree_classifier,
            train_tree_matrix,
            train_is_premium,
            cv=cv5_splitter.split(train_tree_matrix, stratify_labels),
            scoring="f1",
            return_train_score=True,
            n_jobs=-1,
        )
        depth_study_rows.append({
            "max_depth": str(max_depth_val) if max_depth_val is not None else "None (Full)",
            "depth_num": max_depth_val if max_depth_val is not None else 35,
            "Reg_Train_R2": round(float(np.mean(reg_cv["train_score"])), 4),
            "Reg_CV_R2": round(float(np.mean(reg_cv["test_score"])), 4),
            "Cls_Train_F1": round(float(np.mean(cls_cv["train_score"])), 4),
            "Cls_CV_F1": round(float(np.mean(cls_cv["test_score"])), 4),
        })
    depth_study_df = pd.DataFrame(depth_study_rows)
    depth_study_df.to_csv(results_dir / "decision_tree_depth_overfitting.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(depth_study_df["depth_num"], depth_study_df["Reg_Train_R2"], marker="o", label="Train R²")
    axes[0].plot(depth_study_df["depth_num"], depth_study_df["Reg_CV_R2"], marker="s", label="5-Fold CV R²")
    axes[0].set_title("Decision Tree Regressor: Depth vs. Overfitting")
    axes[0].set_xlabel("max_depth (35 = Unbounded)")
    axes[0].set_ylabel("R² Score")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(depth_study_df["depth_num"], depth_study_df["Cls_Train_F1"], marker="o", label="Train F1")
    axes[1].plot(depth_study_df["depth_num"], depth_study_df["Cls_CV_F1"], marker="s", label="5-Fold CV F1")
    axes[1].set_title("Decision Tree Classifier: Depth vs. Overfitting")
    axes[1].set_xlabel("max_depth (35 = Unbounded)")
    axes[1].set_ylabel("F1 Score")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_dt_overfitting.png", dpi=160)
    plt.close(fig)

    # Representative pruned Decision Tree diagram
    representative_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE)
    representative_tree.fit(train_tree_matrix, train_is_premium)
    readable_feature_names = [name.replace("num__", "").replace("cat__", "") for name in tree_feature_names]
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(
        representative_tree,
        feature_names=readable_feature_names,
        class_names=["Standard", "Premium"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Representative Decision Tree Classifier (max_depth=3 for Interpretability)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_dt_representative_tree.png", dpi=160)
    plt.close(fig)

    print("      Tuning DecisionTree & LogisticRegression via 5-fold CV...", flush=True)
    dt_reg_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        param_grid={"max_depth": [8, 12, 16], "min_samples_leaf": [15, 30], "ccp_alpha": [0.0, 1e6]},
        cv=list(cv5_splitter.split(train_tree_matrix, stratify_labels)),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    dt_reg_grid.fit(train_tree_matrix, train_prices)

    dt_cls_grid = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        param_grid={"max_depth": [6, 10, 14], "min_samples_leaf": [15, 30], "ccp_alpha": [0.0, 0.0005]},
        cv=list(cv5_splitter.split(train_tree_matrix, stratify_labels)),
        scoring="roc_auc",
        n_jobs=-1,
    )
    dt_cls_grid.fit(train_tree_matrix, train_is_premium)

    lr_cls_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        param_grid={"C": [0.05, 0.25, 1.0, 5.0], "class_weight": [None, "balanced"]},
        cv=list(cv5_splitter.split(train_cls_matrix, stratify_labels)),
        scoring="roc_auc",
        n_jobs=-1,
    )
    lr_cls_grid.fit(train_cls_matrix, train_is_premium)

    # AdaBoost sensitivity study on stratified 8,000-row subset
    print("      Running AdaBoost (n_estimators x learning_rate) sensitivity grid...", flush=True)
    ada_indices, _ = train_test_split(
        np.arange(len(train_tree_matrix)),
        train_size=min(8000, len(train_tree_matrix)),
        stratify=stratify_labels,
        random_state=RANDOM_STATE,
    )
    ada_subset_matrix = train_tree_matrix[ada_indices]
    ada_subset_prices = train_prices[ada_indices]
    ada_subset_labels = train_is_premium[ada_indices]

    adaboost_grid_rows = []
    for n_estimators_val in [20, 40, 60]:
        for learning_rate_val in [0.05, 0.2, 0.5]:
            adaboost_regressor = AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE),
                n_estimators=n_estimators_val,
                learning_rate=learning_rate_val,
                random_state=RANDOM_STATE,
            )
            reg_ada_cv = cross_validate(
                adaboost_regressor,
                ada_subset_matrix,
                ada_subset_prices,
                cv=3,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            adaboost_classifier = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=RANDOM_STATE),
                n_estimators=n_estimators_val,
                learning_rate=learning_rate_val,
                random_state=RANDOM_STATE,
            )
            cls_ada_cv = cross_validate(
                adaboost_classifier,
                ada_subset_matrix,
                ada_subset_labels,
                cv=3,
                scoring="roc_auc",
                n_jobs=-1,
            )
            adaboost_grid_rows.append({
                "n_estimators": n_estimators_val,
                "learning_rate": learning_rate_val,
                "CV_RMSE": round(float(-np.mean(reg_ada_cv["test_score"])), 2),
                "CV_ROC_AUC": round(float(np.mean(cls_ada_cv["test_score"])), 4),
            })
            print(
                f"         AdaBoost n_est={n_estimators_val}, lr={learning_rate_val} -> "
                f"RMSE=${adaboost_grid_rows[-1]['CV_RMSE']:,.0f}, AUC={adaboost_grid_rows[-1]['CV_ROC_AUC']}",
                flush=True,
            )

    adaboost_grid_df = pd.DataFrame(adaboost_grid_rows)
    adaboost_grid_df.to_csv(results_dir / "adaboost_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rmse_heatmap_table = adaboost_grid_df.pivot(index="learning_rate", columns="n_estimators", values="CV_RMSE")
    sns.heatmap(rmse_heatmap_table, annot=True, fmt=".0f", cmap="YlGnBu_r", ax=axes[0])
    axes[0].set_title("AdaBoost Regressor: CV RMSE (AUD)")
    auc_heatmap_table = adaboost_grid_df.pivot(index="learning_rate", columns="n_estimators", values="CV_ROC_AUC")
    sns.heatmap(auc_heatmap_table, annot=True, fmt=".4f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("AdaBoost Classifier: CV ROC-AUC")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_adaboost_sensitivity.png", dpi=160)
    plt.close(fig)

    best_ada_reg_config = adaboost_grid_df.loc[adaboost_grid_df["CV_RMSE"].idxmin()]
    best_ada_cls_config = adaboost_grid_df.loc[adaboost_grid_df["CV_ROC_AUC"].idxmax()]

    # E06 Default vs Tuned Decision Tree
    default_dt_reg_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="regression")),
        ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
    ])
    tuned_dt_reg_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="regression")),
        ("model", DecisionTreeRegressor(**dt_reg_grid.best_params_, random_state=RANDOM_STATE)),
    ])
    default_dt_cls_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="classification")),
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])
    tuned_dt_cls_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="classification")),
        ("model", DecisionTreeClassifier(**dt_cls_grid.best_params_, class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    experiment_rows.append({
        "Experiment": "E06_Model_Tuning",
        "Variant": "DecisionTree_Default",
        **evaluate_regression_cv(default_dt_reg_pipe, train_features, train_prices, stratify_labels),
        **evaluate_classification_cv(default_dt_cls_pipe, train_features, train_is_premium, stratify_labels),
    })
    experiment_rows.append({
        "Experiment": "E06_Model_Tuning",
        "Variant": "DecisionTree_Tuned_GridSearchCV",
        **evaluate_regression_cv(tuned_dt_reg_pipe, train_features, train_prices, stratify_labels),
        **evaluate_classification_cv(tuned_dt_cls_pipe, train_features, train_is_premium, stratify_labels),
    })

    # E07 Ensemble: Single Decision Tree vs AdaBoost
    tuned_ada_reg_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="regression")),
        ("model", AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE),
            n_estimators=int(best_ada_reg_config["n_estimators"]),
            learning_rate=float(best_ada_reg_config["learning_rate"]),
            random_state=RANDOM_STATE,
        )),
    ])
    tuned_ada_cls_pipe = Pipeline([
        ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="none", task="classification")),
        ("model", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=RANDOM_STATE),
            n_estimators=int(best_ada_cls_config["n_estimators"]),
            learning_rate=float(best_ada_cls_config["learning_rate"]),
            random_state=RANDOM_STATE,
        )),
    ])

    experiment_rows.append({
        "Experiment": "E07_Ensemble",
        "Variant": "Single_DecisionTree_Tuned",
        **evaluate_regression_cv(tuned_dt_reg_pipe, train_features, train_prices, stratify_labels),
        **evaluate_classification_cv(tuned_dt_cls_pipe, train_features, train_is_premium, stratify_labels),
    })
    experiment_rows.append({
        "Experiment": "E07_Ensemble",
        "Variant": "AdaBoost_Ensemble_Tuned",
        **evaluate_regression_cv(tuned_ada_reg_pipe, train_features, train_prices, stratify_labels),
        **evaluate_classification_cv(tuned_ada_cls_pipe, train_features, train_is_premium, stratify_labels),
    })

    # ------------------------------------------------------------------
    # Full 5-Fold CV + Final Held-Out Test Benchmarks
    # ------------------------------------------------------------------
    print("   [Exp] Running full 5-fold CV & Test benchmarks...", flush=True)
    supervised_candidates = {
        "regression": {
            "Linear Regression (Raw-Target OLS)": Pipeline([
                ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="standard", task="regression")),
                ("model", create_linear_regression_model(use_log_target=False)),
            ]),
            "Linear Regression (Log-Target OLS)": Pipeline([
                ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="standard", task="regression")),
                ("model", create_linear_regression_model(use_log_target=True)),
            ]),
            "Decision Tree Regressor (Tuned)": tuned_dt_reg_pipe,
            "AdaBoost Regressor (Tuned)": tuned_ada_reg_pipe,
        },
        "classification": {
            "Logistic Regression (Tuned)": Pipeline([
                ("prep", build_supervised_preprocessor(outlier_bounds=training_outlier_bounds, scaling="standard", task="classification")),
                ("model", LogisticRegression(max_iter=1000, **lr_cls_grid.best_params_, random_state=RANDOM_STATE)),
            ]),
            "Decision Tree Classifier (Tuned)": tuned_dt_cls_pipe,
            "AdaBoost Classifier (Tuned)": tuned_ada_cls_pipe,
        },
    }

    regression_summaries = []
    classification_summaries = []
    fitted_models: dict[str, dict[str, Pipeline]] = {"regression": {}, "classification": {}}
    test_predictions: dict[str, Any] = {"regression": {}, "classification": {}}

    for model_name, candidate_pipeline in supervised_candidates["regression"].items():
        fitted_pipe, summary_row, predicted_prices, _ = benchmark_supervised_model(
            model_name,
            candidate_pipeline,
            train_features,
            train_prices,
            test_features,
            test_prices,
            stratify_labels,
            task="regression",
            cv_folds=CV_FOLDS,
        )
        regression_summaries.append(summary_row)
        fitted_models["regression"][model_name] = fitted_pipe
        test_predictions["regression"][model_name] = predicted_prices

    for model_name, candidate_pipeline in supervised_candidates["classification"].items():
        fitted_pipe, summary_row, predicted_classes, predicted_probs = benchmark_supervised_model(
            model_name,
            candidate_pipeline,
            train_features,
            train_is_premium,
            test_features,
            test_is_premium,
            stratify_labels,
            task="classification",
            cv_folds=CV_FOLDS,
        )
        classification_summaries.append(summary_row)
        fitted_models["classification"][model_name] = fitted_pipe
        test_predictions["classification"][model_name] = {"pred": predicted_classes, "prob": predicted_probs}

    regression_comparison_df = pd.DataFrame(regression_summaries).sort_values("CV_RMSE")
    classification_comparison_df = pd.DataFrame(classification_summaries).sort_values("CV_ROC_AUC", ascending=False)
    regression_comparison_df.to_csv(results_dir / "regression_model_comparison.csv", index=False)
    classification_comparison_df.to_csv(results_dir / "classification_model_comparison.csv", index=False)

    # Regression diagnostics figure
    best_reg_name = str(regression_comparison_df.iloc[0]["Model"])
    log_ols_name = "Linear Regression (Log-Target OLS)"
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
    for row_idx, model_label in enumerate([log_ols_name, best_reg_name]):
        model_preds = test_predictions["regression"][model_label]
        residuals = test_prices - model_preds
        axis_limit = max(np.quantile(test_prices, 0.995), np.quantile(model_preds, 0.995)) / 1e6

        axes[row_idx, 0].scatter(test_prices / 1e6, model_preds / 1e6, alpha=0.25, s=10, color="#2563eb")
        axes[row_idx, 0].plot([0, axis_limit], [0, axis_limit], "r--", linewidth=1.5)
        axes[row_idx, 0].set_xlim(0, axis_limit)
        axes[row_idx, 0].set_ylim(0, axis_limit)
        axes[row_idx, 0].set_title(f"{model_label}: Predicted vs Actual")
        axes[row_idx, 0].set_xlabel("Actual Price (M AUD)")
        axes[row_idx, 0].set_ylabel("Predicted Price (M AUD)")

        axes[row_idx, 1].scatter(model_preds / 1e6, residuals / 1e6, alpha=0.25, s=10, color="#059669")
        axes[row_idx, 1].axhline(0, color="crimson", linestyle="--", linewidth=1.5)
        axes[row_idx, 1].set_xlim(0, axis_limit)
        axes[row_idx, 1].set_title(f"{model_label}: Residuals vs Predicted")
        axes[row_idx, 1].set_xlabel("Predicted Price (M AUD)")
        axes[row_idx, 1].set_ylabel("Residual (Actual - Pred, M AUD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_regression_diagnostics.png", dpi=160)
    plt.close(fig)

    # Classification diagnostics figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    for model_name, pred_dict in test_predictions["classification"].items():
        fpr, tpr, _ = roc_curve(test_is_premium, pred_dict["prob"])
        auc_score = classification_comparison_df.loc[
            classification_comparison_df["Model"] == model_name, "Test_ROC_AUC"
        ].values[0]
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={auc_score:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves on Held-Out Test Set")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    logistic_probs = test_predictions["classification"]["Logistic Regression (Tuned)"]["prob"]
    axes[1].hist(logistic_probs[test_is_premium == 0], bins=30, alpha=0.6, label="Standard (0)", color="#3b82f6")
    axes[1].hist(logistic_probs[test_is_premium == 1], bins=30, alpha=0.6, label="Premium (1)", color="#ef4444")
    axes[1].axvline(0.5, color="black", linestyle="--", label="Default Threshold (0.50)")
    axes[1].set_title("Logistic Regression Predicted Probabilities")
    axes[1].set_xlabel("P(IsPremium = 1)")
    axes[1].legend(fontsize=8)

    best_cls_name = str(classification_comparison_df.iloc[0]["Model"])
    best_cls_preds = test_predictions["classification"][best_cls_name]["pred"]
    ConfusionMatrixDisplay.from_predictions(
        test_is_premium,
        best_cls_preds,
        display_labels=["Standard", "Premium"],
        cmap="Blues",
        ax=axes[2],
    )
    axes[2].set_title(f"{best_cls_name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_classification_diagnostics.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # E08 & E09: Clustering (K-Means++ vs Random Init & Hierarchical)
    # ------------------------------------------------------------------
    print("   [Exp] Running E08 & E09 (K-Means++ & Hierarchical Clustering)...", flush=True)
    clustering_preprocessor = build_clustering_preprocessor(
        scaling="standard",
        outlier_bounds=training_outlier_bounds,
        use_pca=False,
    )
    clustering_feature_matrix = clustering_preprocessor.fit_transform(train_features)

    # Elbow and Silhouette analysis for k=2..8
    k_selection_rows = []
    for num_clusters in range(2, 9):
        kmeans_candidate = KMeans(n_clusters=num_clusters, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels_for_k = kmeans_candidate.fit_predict(clustering_feature_matrix)
        sil_indices, _ = train_test_split(
            np.arange(len(clustering_feature_matrix)),
            train_size=min(5000, len(clustering_feature_matrix)),
            stratify=labels_for_k,
            random_state=RANDOM_STATE,
        )
        cluster_scores = compute_clustering_metrics(clustering_feature_matrix[sil_indices], labels_for_k[sil_indices])
        k_selection_rows.append({
            "k": num_clusters,
            "Inertia": float(kmeans_candidate.inertia_),
            "Iterations": int(kmeans_candidate.n_iter_),
            **cluster_scores,
        })
    k_selection_df = pd.DataFrame(k_selection_rows)
    k_selection_df.to_csv(results_dir / "kmeans_k_selection.csv", index=False)

    non_trivial_k_df = k_selection_df[k_selection_df["k"] >= 3]
    selected_k = int(non_trivial_k_df.loc[non_trivial_k_df["Silhouette"].idxmax(), "k"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(k_selection_df["k"], k_selection_df["Inertia"] / 1e3, marker="o", linewidth=2, color="#2563eb")
    axes[0].axvline(selected_k, color="crimson", linestyle="--", label=f"Selected k={selected_k}")
    axes[0].set_title("K-Means++ Elbow Curve (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (x1,000)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(k_selection_df["k"], k_selection_df["Silhouette"], marker="s", linewidth=2, color="#059669")
    axes[1].axvline(selected_k, color="crimson", linestyle="--", label=f"Selected k={selected_k}")
    axes[1].set_title("K-Means++ Silhouette Score by k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_kmeans_elbow_silhouette.png", dpi=160)
    plt.close(fig)

    # E08: Random vs K-Means++ initialization across 10 seeds
    init_run_rows = []
    eval_sample_indices, _ = train_test_split(
        np.arange(len(clustering_feature_matrix)),
        train_size=min(4000, len(clustering_feature_matrix)),
        random_state=RANDOM_STATE,
    )
    for init_strategy in ["random", "k-means++"]:
        for seed_val in range(10):
            start_time = time.perf_counter()
            kmeans_run = KMeans(n_clusters=selected_k, init=init_strategy, n_init=1, random_state=seed_val)
            run_labels = kmeans_run.fit_predict(clustering_feature_matrix)
            elapsed_sec = time.perf_counter() - start_time
            run_silhouette = float(silhouette_score(clustering_feature_matrix[eval_sample_indices], run_labels[eval_sample_indices]))
            init_run_rows.append({
                "Init_Method": init_strategy,
                "Seed": seed_val,
                "Inertia": float(kmeans_run.inertia_),
                "Iterations": int(kmeans_run.n_iter_),
                "Silhouette": run_silhouette,
                "Train_Time_s": round(elapsed_sec, 3),
            })
    init_runs_df = pd.DataFrame(init_run_rows)
    init_runs_df.to_csv(results_dir / "e08_kmeans_init_runs.csv", index=False)

    init_summary_df = init_runs_df.groupby("Init_Method").agg(
        Inertia_Mean=("Inertia", "mean"),
        Inertia_Std=("Inertia", "std"),
        Iterations_Mean=("Iterations", "mean"),
        Silhouette_Mean=("Silhouette", "mean"),
        Time_Mean_s=("Train_Time_s", "mean"),
    ).reset_index()
    for _, summary_row in init_summary_df.iterrows():
        experiment_rows.append({
            "Experiment": "E08_Initialization",
            "Variant": f"KMeans_{summary_row['Init_Method']}_k{selected_k}",
            "Inertia_Mean": round(float(summary_row["Inertia_Mean"]), 2),
            "Inertia_Std": round(float(summary_row["Inertia_Std"]), 2),
            "Iterations_Mean": round(float(summary_row["Iterations_Mean"]), 2),
            "Silhouette": round(float(summary_row["Silhouette_Mean"]), 4),
            "CV_Time_s": round(float(summary_row["Time_Mean_s"]), 3),
        })

    # E09: K-Means++ vs Hierarchical Clustering on stratified subset (n=2500)
    subset_indices, _ = train_test_split(
        np.arange(len(train_features)),
        train_size=min(2500, len(train_features)),
        stratify=train_features["Type"].fillna("h"),
        random_state=RANDOM_STATE,
    )
    clustering_subset_matrix = clustering_feature_matrix[subset_indices]

    clustering_comparison_rows = []
    start_time = time.perf_counter()
    kmeans_subset = KMeans(n_clusters=selected_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    kmeans_subset_labels = kmeans_subset.fit_predict(clustering_subset_matrix)
    kmeans_subset_time = round(time.perf_counter() - start_time, 3)

    kmeans_subset_metrics = compute_clustering_metrics(clustering_subset_matrix, kmeans_subset_labels)
    clustering_comparison_rows.append({
        "Algorithm": f"K-Means++ (k={selected_k})",
        **kmeans_subset_metrics,
        "Train_Time_s": kmeans_subset_time,
        "Sample_Size": len(clustering_subset_matrix),
    })

    for linkage_method in ["ward", "complete", "average"]:
        start_time = time.perf_counter()
        agglomerative_model = AgglomerativeClustering(n_clusters=selected_k, linkage=linkage_method)
        agglomerative_labels = agglomerative_model.fit_predict(clustering_subset_matrix)
        agglomerative_time = round(time.perf_counter() - start_time, 3)
        agglomerative_metrics = compute_clustering_metrics(clustering_subset_matrix, agglomerative_labels)
        clustering_comparison_rows.append({
            "Algorithm": f"Hierarchical ({linkage_method}, k={selected_k})",
            **agglomerative_metrics,
            "Train_Time_s": agglomerative_time,
            "Sample_Size": len(clustering_subset_matrix),
        })
        experiment_rows.append({
            "Experiment": "E09_Clustering",
            "Variant": f"Hierarchical_{linkage_method}_k{selected_k}",
            "Silhouette": round(agglomerative_metrics["Silhouette"], 4),
            "DaviesBouldin": round(agglomerative_metrics["DaviesBouldin"], 4),
            "CalinskiHarabasz": round(agglomerative_metrics["CalinskiHarabasz"], 2),
            "CV_Time_s": agglomerative_time,
        })

    experiment_rows.append({
        "Experiment": "E09_Clustering",
        "Variant": f"KMeans++_k{selected_k}",
        "Silhouette": round(kmeans_subset_metrics["Silhouette"], 4),
        "DaviesBouldin": round(kmeans_subset_metrics["DaviesBouldin"], 4),
        "CalinskiHarabasz": round(kmeans_subset_metrics["CalinskiHarabasz"], 2),
        "CV_Time_s": kmeans_subset_time,
    })

    clustering_comparison_df = pd.DataFrame(clustering_comparison_rows)
    clustering_comparison_df.to_csv(results_dir / "clustering_comparison.csv", index=False)

    # Hierarchical Dendrogram (Ward linkage)
    ward_linkage_matrix = linkage(clustering_subset_matrix, method="ward")
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    dendrogram(
        ward_linkage_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=45,
        leaf_font_size=8,
        show_contracted=True,
        ax=ax,
    )
    ax.set_title(f"Agglomerative Hierarchical Clustering Dendrogram (Ward Linkage, n={len(clustering_subset_matrix)} Stratified Sample)")
    ax.set_xlabel("Cluster / Sample Count")
    ax.set_ylabel("Ward Merge Distance")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_hierarchical_dendrogram.png", dpi=160)
    plt.close(fig)

    # Final deployable K-Means++ pipeline on full training features
    final_kmeans_pipeline = Pipeline([
        ("prep", build_clustering_preprocessor(scaling="standard", outlier_bounds=training_outlier_bounds, use_pca=False)),
        ("cluster", KMeans(n_clusters=selected_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
    ])
    start_time = time.perf_counter()
    train_cluster_ids = final_kmeans_pipeline.fit_predict(train_features)
    kmeans_full_train_time = round(time.perf_counter() - start_time, 3)

    transformed_cluster_matrix = final_kmeans_pipeline.named_steps["prep"].transform(train_features)
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    cluster_coords_2d = pca_2d.fit_transform(transformed_cluster_matrix)

    profile_source_df = train_full_df.copy()
    profile_source_df["Cluster"] = train_cluster_ids
    profile_source_df["PCA1"] = cluster_coords_2d[:, 0]
    profile_source_df["PCA2"] = cluster_coords_2d[:, 1]

    cluster_profiles_df = (
        profile_source_df.groupby("Cluster")
        .agg(
            Count=("Price", "size"),
            Share_Pct=("Price", lambda series: round(len(series) / len(profile_source_df) * 100, 1)),
            Mean_Rooms=("Rooms", "mean"),
            Mean_Distance_km=("Distance", "mean"),
            Median_Landsize=("Landsize", "median"),
            Median_BuildingArea=("BuildingArea", "median"),
            Dominant_Type=("Type", lambda series: series.mode().iloc[0] if len(series.mode()) else "h"),
            Dominant_Region=("Regionname", lambda series: series.mode().iloc[0] if len(series.mode()) else "Unknown"),
            PostHoc_Median_Price=("Price", "median"),
            PostHoc_Premium_Rate=("IsPremium", "mean"),
        )
        .round(2)
        .reset_index()
    )
    cluster_profiles_df.to_csv(results_dir / "cluster_profiles.csv", index=False)

    # Cluster visualizations
    cluster_plot_sample = profile_source_df.sample(min(4000, len(profile_source_df)), random_state=RANDOM_STATE)
    cluster_plotly_fig = px.scatter(
        cluster_plot_sample,
        x="PCA1",
        y="PCA2",
        color=cluster_plot_sample["Cluster"].astype(str),
        hover_data=["Suburb", "Type", "Rooms", "Distance"],
        opacity=0.65,
        title=f"K-Means++ Property Segments (k={selected_k}) Projected via 2D PCA",
        labels={"color": "Property Segment"},
    )
    cluster_plotly_fig.update_layout(template="plotly_white")
    cluster_plotly_fig.write_json(str(figures_dir / "model_clusters_pca2d.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for cluster_id, group_df in cluster_plot_sample.groupby("Cluster"):
        axes[0].scatter(group_df["PCA1"], group_df["PCA2"], s=10, alpha=0.5, label=f"Segment {cluster_id}")
    axes[0].set_title(f"K-Means++ Segments (k={selected_k}) in 2D PCA Space")
    axes[0].set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[0].legend(fontsize=8)

    geo_cluster_df = cluster_plot_sample.dropna(subset=["Lattitude", "Longtitude"])
    for cluster_id, group_df in geo_cluster_df.groupby("Cluster"):
        axes[1].scatter(group_df["Longtitude"], group_df["Lattitude"], s=8, alpha=0.45, label=f"Segment {cluster_id}")
    axes[1].set_title(f"Geospatial Distribution of K-Means++ Segments (k={selected_k})")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_clusters_pca_geo.png", dpi=160)
    plt.close(fig)

    experiments_df = pd.DataFrame(experiment_rows)
    experiments_df.to_csv(results_dir / "experiments_e01_to_e09.csv", index=False)

    tuning_summary = {
        "DecisionTreeRegressor_best_params": dt_reg_grid.best_params_,
        "DecisionTreeClassifier_best_params": dt_cls_grid.best_params_,
        "LogisticRegression_best_params": lr_cls_grid.best_params_,
        "AdaBoostRegressor_best": best_ada_reg_config.to_dict(),
        "AdaBoostClassifier_best": best_ada_cls_config.to_dict(),
        "KMeans_selected_k": selected_k,
        "KMeans_full_train_time_s": kmeans_full_train_time,
        "KMeans_model_size_KB": measure_model_size_kb(final_kmeans_pipeline),
    }
    with open(results_dir / "tuning_and_clustering_summary.json", "w", encoding="utf-8") as file:
        json.dump(tuning_summary, file, indent=2)

    return {
        "experiments_df": experiments_df,
        "regression_df": regression_comparison_df,
        "classification_df": classification_comparison_df,
        "clustering_comparison_df": clustering_comparison_df,
        "cluster_profiles_df": cluster_profiles_df,
        "fitted_models": fitted_models,
        "final_kmeans_pipe": final_kmeans_pipeline,
        "kmeans_pca2": pca_2d,
        "tuning_info": tuning_summary,
        "test_predictions": test_predictions,
    }
