"""Automated tests written as simple plain functions (no OOP)."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLUSTERING_CATEGORICAL_FEATURES,
    CLUSTERING_NUMERIC_FEATURES,
    DATA_SAMPLES_DIR,
    LEAKAGE_COLUMNS,
    MODELS_DIR,
    RAW_DATA_PATH,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
)
from src.data_loader import clean_and_prepare_dataset, load_raw_data, prepare_inference_features
from src.preprocessing import (
    build_clustering_preprocessor,
    build_supervised_preprocessor,
    compute_iqr_outlier_bounds,
)


def test_raw_dataset_requirements() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df, _ = clean_and_prepare_dataset(raw_df)
    assert len(raw_df) >= 10_000, "Raw dataset must have at least 10,000 rows"
    assert raw_df.shape[1] >= 10, "Raw dataset must have at least 10 columns"
    assert len(clean_df) >= 10_000, "Clean labeled dataset must have at least 10,000 rows"


def test_leakage_columns_removed_and_anomalies_sanitized() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df, _ = clean_and_prepare_dataset(raw_df)
    for forbidden_col in LEAKAGE_COLUMNS + ["Address", "Date"]:
        assert forbidden_col not in clean_df.columns, f"{forbidden_col} should be dropped"
    assert (clean_df["YearBuilt"] < 1835).sum() == 0
    assert (clean_df["YearBuilt"] > 2018).sum() == 0
    assert (clean_df["BuildingArea"] <= 0).sum() == 0


def test_clustering_excludes_targets() -> None:
    clustering_columns = set(CLUSTERING_NUMERIC_FEATURES + CLUSTERING_CATEGORICAL_FEATURES)
    assert TARGET_REGRESSION not in clustering_columns
    assert TARGET_CLASSIFICATION not in clustering_columns
    assert "Method" not in clustering_columns


def test_inference_validation_reordered_unknown_invalid() -> None:
    test_input_df = pd.DataFrame(
        [
            {
                "Type": "h",
                "Rooms": 3,
                "Suburb": "Unseen_Suburb_XYZ",
                "SellerG": "Unseen_Agency",
                "Distance": 12.0,
                "Landsize": np.nan,
                "BuildingArea": np.nan,
                "Method": "S",
            },
            {
                "Type": "invalid_type",
                "Rooms": -1,
                "Suburb": "Richmond",
                "SellerG": "Jellis",
                "Distance": -5.0,
                "Landsize": 300.0,
                "BuildingArea": 120.0,
            },
        ]
    )
    reordered_df = test_input_df[list(reversed(test_input_df.columns))]
    valid_df, validation_report, _ = prepare_inference_features(reordered_df)

    assert len(valid_df) == 1
    assert bool(validation_report.loc[0, "is_valid"]) is True
    assert bool(validation_report.loc[1, "is_valid"]) is False
    assert "Rooms" in validation_report.loc[1, "errors"]
    assert "Type" in validation_report.loc[1, "errors"]


def test_preprocessor_outputs_no_nans() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df, _ = clean_and_prepare_dataset(raw_df)
    feature_columns = [col for col in clean_df.columns if col not in (TARGET_REGRESSION, TARGET_CLASSIFICATION)]
    sample_features = clean_df[feature_columns].iloc[:400].copy()
    sample_prices = clean_df[TARGET_REGRESSION].iloc[:400].to_numpy()

    outlier_bounds = compute_iqr_outlier_bounds(sample_features)
    supervised_prep = build_supervised_preprocessor(outlier_bounds=outlier_bounds, scaling="standard", task="regression")
    transformed_matrix = supervised_prep.fit_transform(sample_features, sample_prices)
    assert not np.isnan(transformed_matrix).any()

    clustering_prep = build_clustering_preprocessor(outlier_bounds=outlier_bounds, scaling="standard")
    clustering_matrix = clustering_prep.fit_transform(sample_features)
    assert not np.isnan(clustering_matrix).any()


def test_saved_models_score_edge_case_csv() -> None:
    reg_model_path = MODELS_DIR / "best_regression_model.joblib"
    cls_model_path = MODELS_DIR / "best_classification_model.joblib"
    kmeans_model_path = MODELS_DIR / "cluster_kmeans_plus.joblib"
    assert reg_model_path.exists() and cls_model_path.exists() and kmeans_model_path.exists()

    reg_model = joblib.load(reg_model_path)
    cls_model = joblib.load(cls_model_path)
    kmeans_model = joblib.load(kmeans_model_path)

    edge_case_df = pd.read_csv(DATA_SAMPLES_DIR / "sample_live_test_edge_cases.csv")
    valid_df, validation_report, _ = prepare_inference_features(edge_case_df)
    assert len(valid_df) > 0
    assert (~validation_report["is_valid"]).sum() > 0

    predicted_prices = reg_model.predict(valid_df)
    predicted_probs = cls_model.predict_proba(valid_df)[:, 1]
    predicted_clusters = kmeans_model.predict(valid_df)

    assert np.all(predicted_prices > 0)
    assert np.all((predicted_probs >= 0.0) & (predicted_probs <= 1.0))
    assert len(predicted_clusters) == len(valid_df)


def run_all_tests() -> None:
    test_functions = [
        test_raw_dataset_requirements,
        test_leakage_columns_removed_and_anomalies_sanitized,
        test_clustering_excludes_targets,
        test_inference_validation_reordered_unknown_invalid,
        test_preprocessor_outputs_no_nans,
        test_saved_models_score_edge_case_csv,
    ]
    for test_fn in test_functions:
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print(f"\nAll {len(test_functions)} tests passed successfully!")


if __name__ == "__main__":
    run_all_tests()
