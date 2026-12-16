"""Master end-to-end training, experimentation, bonus evaluation, and artifact saving script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bonus import (
    run_automatic_model_selection,
    run_dynamic_threshold_analysis,
    run_robustness_testing,
    run_shap_explainability,
)
from src.config import (
    DATA_PROCESSED_DIR,
    DATA_SAMPLES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RESULTS_DIR,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    TEST_SIZE,
)
from src.data_loader import clean_and_prepare_dataset, load_raw_data
from src.eda import run_eda
from src.experiments import run_controlled_experiments


def generate_sample_csv_files(test_features_df: pd.DataFrame, samples_dir: Path = DATA_SAMPLES_DIR) -> None:
    """Create clean and edge-case sample CSV files for live testing and demonstration."""
    samples_dir.mkdir(parents=True, exist_ok=True)

    clean_sample_df = test_features_df.sample(min(15, len(test_features_df)), random_state=RANDOM_STATE).reset_index(drop=True)
    clean_sample_df.to_csv(samples_dir / "sample_clean_properties.csv", index=False)

    edge_case_df = test_features_df.sample(8, random_state=RANDOM_STATE + 7).reset_index(drop=True)
    edge_case_df.loc[0, ["BuildingArea", "YearBuilt", "Landsize", "CouncilArea"]] = np.nan
    edge_case_df.loc[1, "Suburb"] = "New_Future_Suburb"
    edge_case_df.loc[1, "SellerG"] = "Boutique_Unknown_Realty"
    edge_case_df.loc[2, "Rooms"] = 7
    edge_case_df.loc[2, "Landsize"] = 4500.0
    edge_case_df.loc[2, "BuildingArea"] = 680.0
    edge_case_df.loc[3, "Distance"] = -5.0
    edge_case_df.loc[3, "Type"] = "mansion"
    edge_case_df.loc[4, "YearBuilt"] = 1150.0
    edge_case_df.loc[4, "Rooms"] = 0

    reversed_columns = list(reversed(edge_case_df.columns.tolist()))
    edge_case_df = edge_case_df[reversed_columns]
    edge_case_df.to_csv(samples_dir / "sample_live_test_edge_cases.csv", index=False)


def main() -> None:
    print("1/6 Loading and auditing raw Melbourne housing data...")
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df, cleaning_log = clean_and_prepare_dataset(raw_df)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(DATA_PROCESSED_DIR / "melbourne_clean.csv", index=False)
    with open(RESULTS_DIR / "cleaning_log.json", "w", encoding="utf-8") as file:
        json.dump(cleaning_log, file, indent=2)
    print(f"   Raw: ({cleaning_log['raw_rows']}, {cleaning_log['raw_cols']}) -> Clean labeled: {cleaning_log['clean_shape']}")

    print("2/6 Creating stratified 80/20 train/test split...")
    feature_columns = [col for col in clean_df.columns if col not in (TARGET_REGRESSION, TARGET_CLASSIFICATION)]
    stratify_key = clean_df[TARGET_CLASSIFICATION].astype(str) + "_" + clean_df["Type"].astype(str)
    train_indices, test_indices = train_test_split(
        np.arange(len(clean_df)),
        test_size=TEST_SIZE,
        stratify=stratify_key,
        random_state=RANDOM_STATE,
    )

    train_full_df = clean_df.iloc[train_indices].reset_index(drop=True)
    test_full_df = clean_df.iloc[test_indices].reset_index(drop=True)

    train_features = train_full_df[feature_columns].copy()
    train_prices = train_full_df[TARGET_REGRESSION].to_numpy()
    train_is_premium = train_full_df[TARGET_CLASSIFICATION].to_numpy()

    test_features = test_full_df[feature_columns].copy()
    test_prices = test_full_df[TARGET_REGRESSION].to_numpy()
    test_is_premium = test_full_df[TARGET_CLASSIFICATION].to_numpy()

    generate_sample_csv_files(test_features)

    print("3/6 Running Exploratory Data Analysis (8 plot types + 12 analytical Q&As)...")
    eda_summary = run_eda(raw_df, clean_df, figures_dir=FIGURES_DIR, results_dir=RESULTS_DIR)
    print(f"   Generated {len(eda_summary['questions_answers'])} Q&As and {len(eda_summary['insights'])} insights.")

    print("4/6 Running Controlled Experiments (E01-E09), Model Tuning & Clustering...")
    experiment_outputs = run_controlled_experiments(
        train_features=train_features,
        train_prices=train_prices,
        train_is_premium=train_is_premium,
        test_features=test_features,
        test_prices=test_prices,
        test_is_premium=test_is_premium,
        train_full_df=train_full_df,
        results_dir=RESULTS_DIR,
        figures_dir=FIGURES_DIR,
    )

    print("\n--- Regression Summary ---")
    print(experiment_outputs["regression_df"][["Model", "CV_RMSE", "CV_R2", "Test_RMSE", "Test_MAE", "Test_R2", "Train_Time_s"]].to_string(index=False))
    print("\n--- Classification Summary ---")
    print(experiment_outputs["classification_df"][["Model", "CV_ROC_AUC", "CV_F1", "Test_ROC_AUC", "Test_F1", "Test_Accuracy", "Train_Time_s"]].to_string(index=False))
    print("\n--- Clustering Summary ---")
    print(experiment_outputs["clustering_comparison_df"].to_string(index=False))

    print("\n5/6 Running Bonus Challenges (Automatic Selection, SHAP XAI, Robustness, Dynamic Threshold)...")
    registry = run_automatic_model_selection(
        regression_df=experiment_outputs["regression_df"],
        classification_df=experiment_outputs["classification_df"],
        clustering_df=experiment_outputs["clustering_comparison_df"],
        fitted_models=experiment_outputs["fitted_models"],
        kmeans_pipeline=experiment_outputs["final_kmeans_pipe"],
        kmeans_pca2d=experiment_outputs["kmeans_pca2"],
        tuning_summary=experiment_outputs["tuning_info"],
        models_dir=MODELS_DIR,
    )

    best_reg_name = registry["selected_models"]["regression"]["winner"]
    best_cls_name = registry["selected_models"]["classification"]["winner"]
    best_reg_pipeline = experiment_outputs["fitted_models"]["regression"][best_reg_name]
    best_cls_pipeline = experiment_outputs["fitted_models"]["classification"][best_cls_name]

    dt_reg_pipeline = experiment_outputs["fitted_models"]["regression"]["Decision Tree Regressor (Tuned)"]
    lr_cls_pipeline = experiment_outputs["fitted_models"]["classification"]["Logistic Regression (Tuned)"]
    shap_summary = run_shap_explainability(
        dt_reg_pipeline,
        lr_cls_pipeline,
        train_features,
        test_features,
        results_dir=RESULTS_DIR,
        figures_dir=FIGURES_DIR,
    )
    with open(RESULTS_DIR / "bonus_shap_summary.json", "w", encoding="utf-8") as file:
        json.dump(shap_summary, file, indent=2)

    robustness_df = run_robustness_testing(
        best_reg_pipeline,
        best_cls_pipeline,
        test_features,
        test_prices,
        test_is_premium,
        results_dir=RESULTS_DIR,
        figures_dir=FIGURES_DIR,
    )
    print("\n--- Robustness Summary ---")
    print(robustness_df.to_string(index=False))

    best_cls_probabilities = experiment_outputs["test_predictions"]["classification"][best_cls_name]["prob"]
    run_dynamic_threshold_analysis(
        test_is_premium,
        best_cls_probabilities,
        results_dir=RESULTS_DIR,
        figures_dir=FIGURES_DIR,
    )

    evaluation_bundle = {
        "y_test_cls": test_is_premium,
        "y_test_reg": test_prices,
        "cls_probs": {name: info["prob"] for name, info in experiment_outputs["test_predictions"]["classification"].items()},
        "reg_preds": experiment_outputs["test_predictions"]["regression"],
        "suburb_options": sorted(clean_df["Suburb"].dropna().unique().tolist()),
        "seller_options": sorted(clean_df["SellerG"].dropna().unique().tolist()),
        "council_options": sorted(clean_df["CouncilArea"].dropna().unique().tolist()),
        "region_options": sorted(clean_df["Regionname"].dropna().unique().tolist()),
    }
    joblib.dump(evaluation_bundle, MODELS_DIR / "app_eval_bundle.joblib", compress=3)

    print("\n6/6 Pipeline complete! All models, figures, sample CSVs, and results saved.")


if __name__ == "__main__":
    main()
