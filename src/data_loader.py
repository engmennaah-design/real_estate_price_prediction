"""Data loading, raw dataset auditing, data cleaning, and inference input validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    PREMIUM_PRICE_THRESHOLD,
    RAW_CATEGORICAL_FEATURES,
    RAW_DATA_PATH,
    RAW_NUMERIC_FEATURES,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    TIME_DERIVED_FEATURES,
    VALIDATION_BOUNDS,
)


def load_raw_data(file_path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Melbourne housing CSV file without altering any values."""
    return pd.read_csv(file_path)


def audit_raw_data(raw_dataframe: pd.DataFrame) -> dict[str, Any]:
    """Inspect missing values, duplicates, invalid records, and price missingness by Method."""
    missing_counts = raw_dataframe.isna().sum()
    missing_percentages = (raw_dataframe.isna().mean() * 100).round(2)

    missing_summary_table = pd.DataFrame(
        {
            "column": missing_counts.index,
            "dtype": [str(raw_dataframe[col].dtype) for col in missing_counts.index],
            "missing_count": missing_counts.values,
            "missing_pct": missing_percentages.values,
            "nunique": [int(raw_dataframe[col].nunique(dropna=True)) for col in missing_counts.index],
        }
    ).sort_values("missing_pct", ascending=False)

    price_missing_by_method = (
        raw_dataframe.groupby("Method")["Price"]
        .agg(
            total="size",
            missing=lambda series: int(series.isna().sum()),
            missing_rate=lambda series: round(float(series.isna().mean() * 100), 2),
        )
        .reset_index()
        .sort_values("missing_rate", ascending=False)
    )

    invalid_records_summary = {
        "exact_duplicates": int(raw_dataframe.duplicated().sum()),
        "missing_price_rows": int(raw_dataframe["Price"].isna().sum()),
        "year_built_lt_1835_or_gt_2018": int(
            ((raw_dataframe["YearBuilt"] < 1835) | (raw_dataframe["YearBuilt"] > 2018)).sum()
        ),
        "building_area_zero": int((raw_dataframe["BuildingArea"] == 0).sum()),
        "building_area_gt_3000": int((raw_dataframe["BuildingArea"] > 3000).sum()),
        "landsize_zero_houses": int(
            ((raw_dataframe["Landsize"] == 0) & (raw_dataframe["Type"] == "h")).sum()
        ),
        "landsize_gt_50000": int((raw_dataframe["Landsize"] > 50000).sum()),
        "bedroom2_gt_15": int((raw_dataframe["Bedroom2"] > 15).sum()),
        "bathroom_zero": int((raw_dataframe["Bathroom"] == 0).sum()),
    }

    return {
        "raw_shape": tuple(raw_dataframe.shape),
        "missing_table": missing_summary_table,
        "price_missing_by_method": price_missing_by_method,
        "invalid_summary": invalid_records_summary,
    }


def extract_sale_date_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert Date strings (DD/MM/YYYY) into SaleYear, SaleMonth, and SaleQuarter."""
    updated_df = dataframe.copy()
    if "Date" in updated_df.columns:
        parsed_dates = pd.to_datetime(updated_df["Date"], dayfirst=True, errors="coerce")
        updated_df["SaleYear"] = parsed_dates.dt.year.fillna(2017).astype(int)
        updated_df["SaleMonth"] = parsed_dates.dt.month.fillna(6).astype(int)
        updated_df["SaleQuarter"] = parsed_dates.dt.quarter.fillna(2).astype(int)
    else:
        default_time_values = [("SaleYear", 2017), ("SaleMonth", 6), ("SaleQuarter", 2)]
        for column_name, default_value in default_time_values:
            if column_name not in updated_df.columns:
                updated_df[column_name] = default_value
            else:
                updated_df[column_name] = (
                    pd.to_numeric(updated_df[column_name], errors="coerce").fillna(default_value).astype(int)
                )
    return updated_df


def clean_and_prepare_dataset(raw_dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean raw property records and create targets without any data leakage.

    Steps:
    1. Trim extra whitespace in text columns and remove exact duplicate rows.
    2. Extract SaleYear, SaleMonth, SaleQuarter from Date.
    3. Drop rows where Price is missing (undisclosed sales cannot supervise Price models).
    4. Replace physically impossible values with NaN so the training pipeline imputes them cleanly.
    5. Create binary classification target IsPremium (Price >= $1,250,000 AUD).
    6. Drop leakage and ID columns (Method, Address, Date).
    """
    cleaning_log: dict[str, Any] = {
        "raw_rows": len(raw_dataframe),
        "raw_cols": raw_dataframe.shape[1],
    }
    cleaned_df = raw_dataframe.copy()

    # Remove leading/trailing whitespace from text columns
    for column_name in cleaned_df.select_dtypes(include="object").columns:
        cleaned_df[column_name] = cleaned_df[column_name].where(
            cleaned_df[column_name].isna(),
            cleaned_df[column_name].astype(str).str.strip(),
        )

    # Remove exact duplicate rows
    duplicate_count = int(cleaned_df.duplicated().sum())
    if duplicate_count > 0:
        cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
    cleaning_log["duplicates_removed"] = duplicate_count

    # Extract sale date components before dropping raw Date column
    cleaned_df = extract_sale_date_features(cleaned_df)

    # Remove rows without a disclosed sale price
    missing_price_count = int(cleaned_df[TARGET_REGRESSION].isna().sum())
    cleaned_df = cleaned_df.dropna(subset=[TARGET_REGRESSION]).reset_index(drop=True)
    cleaning_log["rows_dropped_missing_price"] = missing_price_count
    cleaning_log["labeled_rows"] = len(cleaned_df)

    # Convert physically impossible entry errors to NaN
    invalid_year_mask = (cleaned_df["YearBuilt"] < 1835) | (cleaned_df["YearBuilt"] > 2018)
    invalid_building_area_mask = (cleaned_df["BuildingArea"] <= 0) | (cleaned_df["BuildingArea"] > 5000)
    invalid_landsize_mask = ((cleaned_df["Landsize"] == 0) & (cleaned_df["Type"] == "h")) | (
        cleaned_df["Landsize"] > 100_000
    )
    invalid_bedroom_mask = cleaned_df["Bedroom2"] > 15

    cleaning_log["anomalies_to_nan"] = {
        "YearBuilt_invalid": int(invalid_year_mask.sum()),
        "BuildingArea_invalid": int(invalid_building_area_mask.sum()),
        "Landsize_invalid": int(invalid_landsize_mask.sum()),
        "Bedroom2_gt_15": int(invalid_bedroom_mask.sum()),
    }

    cleaned_df.loc[invalid_year_mask, "YearBuilt"] = np.nan
    cleaned_df.loc[invalid_building_area_mask, "BuildingArea"] = np.nan
    cleaned_df.loc[invalid_landsize_mask, "Landsize"] = np.nan
    cleaned_df.loc[invalid_bedroom_mask, "Bedroom2"] = np.nan

    # Create binary classification target
    cleaned_df[TARGET_CLASSIFICATION] = (cleaned_df[TARGET_REGRESSION] >= PREMIUM_PRICE_THRESHOLD).astype(int)
    cleaning_log["premium_positive_rate"] = round(float(cleaned_df[TARGET_CLASSIFICATION].mean()), 4)

    # Drop post-outcome leakage and identifier columns
    columns_to_drop = [col for col in LEAKAGE_COLUMNS + ID_COLUMNS + ["Date"] if col in cleaned_df.columns]
    cleaned_df = cleaned_df.drop(columns=columns_to_drop)
    cleaning_log["dropped_columns"] = columns_to_drop
    cleaning_log["clean_shape"] = tuple(cleaned_df.shape)

    return cleaned_df, cleaning_log


def prepare_inference_features(
    input_dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Validate and standardize user/CSV records before model prediction.

    Handles reordered columns, extra columns, missing optional columns,
    unknown categories, and row-level domain bounds checking.
    """
    expected_columns = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES + TIME_DERIVED_FEATURES
    schema_warnings: list[str] = []

    if input_dataframe.empty:
        empty_features = pd.DataFrame(columns=expected_columns)
        empty_report = pd.DataFrame(columns=["row_index", "is_valid", "errors"])
        return empty_features, empty_report, ["Uploaded dataset is empty."]

    working_df = input_dataframe.reset_index(drop=True).copy()
    working_df.columns = [str(col).strip() for col in working_df.columns]
    working_df = extract_sale_date_features(working_df)

    required_core_columns = ["Rooms", "Type"]
    missing_core_columns = [col for col in required_core_columns if col not in working_df.columns]
    if missing_core_columns:
        schema_warnings.append(
            f"Missing core required columns: {missing_core_columns}. Rows cannot be reliably validated."
        )

    missing_optional_columns = [
        col for col in expected_columns if col not in working_df.columns and col not in required_core_columns
    ]
    if missing_optional_columns:
        schema_warnings.append(
            f"Missing optional columns filled as NaN (pipeline will impute): {missing_optional_columns}"
        )
        for col in missing_optional_columns:
            working_df[col] = np.nan

    for col in required_core_columns:
        if col not in working_df.columns:
            working_df[col] = np.nan

    ignored_extra_columns = [
        col
        for col in working_df.columns
        if col not in expected_columns and col not in ("Date", TARGET_REGRESSION, TARGET_CLASSIFICATION)
    ]
    if ignored_extra_columns:
        schema_warnings.append(f"Extra columns ignored during inference: {ignored_extra_columns}")

    # Align columns in the exact order expected by the trained pipeline
    aligned_df = working_df[expected_columns].copy()

    # Clean categorical values
    for col in RAW_CATEGORICAL_FEATURES:
        aligned_df[col] = aligned_df[col].where(aligned_df[col].isna(), aligned_df[col].astype(str).str.strip())
        aligned_df.loc[aligned_df[col].isin(["", "nan", "None", "NULL", "null"]), col] = np.nan

    row_error_lists: list[list[str]] = [[] for _ in range(len(aligned_df))]

    # Parse numeric columns and verify domain bounds
    for col in RAW_NUMERIC_FEATURES:
        original_values = aligned_df[col]
        numeric_values = pd.to_numeric(original_values, errors="coerce")
        non_numeric_mask = original_values.notna() & numeric_values.isna()
        for row_idx in aligned_df.index[non_numeric_mask]:
            row_error_lists[row_idx].append(f"{col}='{original_values.loc[row_idx]}' is not numeric")
        aligned_df[col] = numeric_values

        if col in VALIDATION_BOUNDS:
            min_allowed, max_allowed = VALIDATION_BOUNDS[col]
            out_of_range_mask = numeric_values.notna() & (
                (numeric_values < min_allowed) | (numeric_values > max_allowed)
            )
            for row_idx in aligned_df.index[out_of_range_mask]:
                row_error_lists[row_idx].append(
                    f"{col}={numeric_values.loc[row_idx]} outside valid range [{min_allowed}, {max_allowed}]"
                )

    # Validate required fields (Rooms and Type)
    for row_idx in aligned_df.index:
        if pd.isna(aligned_df.loc[row_idx, "Rooms"]):
            row_error_lists[row_idx].append("Rooms is required and cannot be missing")
        property_type = aligned_df.loc[row_idx, "Type"]
        if pd.isna(property_type):
            row_error_lists[row_idx].append("Type is required ('h', 'u', or 't')")
        elif str(property_type).lower() not in {"h", "u", "t"}:
            row_error_lists[row_idx].append(
                f"Type='{property_type}' invalid (expected 'h', 'u', or 't')"
            )
        else:
            aligned_df.loc[row_idx, "Type"] = str(property_type).lower()

    validation_rows = []
    for row_idx in range(len(aligned_df)):
        errors_for_row = row_error_lists[row_idx]
        validation_rows.append(
            {
                "row_index": row_idx,
                "is_valid": len(errors_for_row) == 0,
                "errors": "; ".join(errors_for_row) if errors_for_row else "",
            }
        )

    validation_report = pd.DataFrame(validation_rows)
    valid_row_mask = validation_report["is_valid"].values
    valid_features_df = aligned_df.loc[valid_row_mask].copy()
    return valid_features_df, validation_report, schema_warnings


DEFAULT_OUTLIER_COLUMNS = [
    "Landsize",
    "BuildingArea",
    "Distance",
    "Propertycount",
    "Bedroom2",
    "Bathroom",
    "Car",
]


def compute_iqr_outlier_bounds(
    training_df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> dict[str, tuple[float, float]]:
    """Compute lower and upper IQR outlier bounds strictly from training data."""
    target_columns = columns if columns is not None else DEFAULT_OUTLIER_COLUMNS
    learned_bounds: dict[str, tuple[float, float]] = {}

    for column_name in target_columns:
        if column_name in training_df.columns:
            numeric_series = pd.to_numeric(training_df[column_name], errors="coerce").dropna()
            if len(numeric_series) > 0:
                q1 = float(numeric_series.quantile(0.25))
                q3 = float(numeric_series.quantile(0.75))
                iqr_width = max(q3 - q1, 1e-6)
                lower_bound = q1 - iqr_multiplier * iqr_width
                if column_name not in ("Lattitude", "Longtitude"):
                    lower_bound = max(0.0, lower_bound)
                upper_bound = q3 + iqr_multiplier * iqr_width
                learned_bounds[column_name] = (lower_bound, upper_bound)

    return learned_bounds
