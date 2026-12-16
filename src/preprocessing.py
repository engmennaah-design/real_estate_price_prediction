"""Function-based preprocessing pipelines (no OOP), feature engineering, and outlier capping."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.config import (
    CLUSTERING_CATEGORICAL_FEATURES,
    CLUSTERING_NUMERIC_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    MELBOURNE_CBD_COORDS,
    RANDOM_STATE,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    TIME_DERIVED_FEATURES,
)

DEFAULT_OUTLIER_COLUMNS = [
    "Landsize",
    "BuildingArea",
    "Distance",
    "Propertycount",
    "Bedroom2",
    "Bathroom",
    "Car",
]


def compute_distance_to_cbd_km(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    """Compute Haversine great-circle distance (km) from Melbourne CBD."""
    earth_radius_km = 6371.0
    lat1_rad = np.radians(latitudes)
    lon1_rad = np.radians(longitudes)
    lat2_rad = np.radians(MELBOURNE_CBD_COORDS[0])
    lon2_rad = np.radians(MELBOURNE_CBD_COORDS[1])

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    haversine_term = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    return earth_radius_km * 2.0 * np.arcsin(np.sqrt(np.clip(haversine_term, 0.0, 1.0)))


def add_real_estate_features(dataframe: pd.DataFrame, enabled: bool = True) -> pd.DataFrame:
    """Create domain-engineered property features without using target information."""
    updated_df = dataframe.copy()
    if not enabled:
        return updated_df

    sale_year = pd.to_numeric(updated_df.get("SaleYear", 2017), errors="coerce").fillna(2017)
    year_built = pd.to_numeric(updated_df.get("YearBuilt"), errors="coerce")
    rooms = pd.to_numeric(updated_df.get("Rooms"), errors="coerce").fillna(1.0)
    bathrooms = pd.to_numeric(updated_df.get("Bathroom"), errors="coerce").fillna(1.0).clip(lower=1.0)
    building_area = pd.to_numeric(updated_df.get("BuildingArea"), errors="coerce")
    landsize = pd.to_numeric(updated_df.get("Landsize"), errors="coerce").clip(lower=1.0)

    latitude = pd.to_numeric(updated_df.get("Lattitude"), errors="coerce")
    longitude = pd.to_numeric(updated_df.get("Longtitude"), errors="coerce")
    geo_distance = pd.Series(np.nan, index=updated_df.index, dtype=float)
    valid_coords_mask = latitude.notna() & longitude.notna()
    if valid_coords_mask.any():
        geo_distance.loc[valid_coords_mask] = compute_distance_to_cbd_km(
            latitude.loc[valid_coords_mask].to_numpy(),
            longitude.loc[valid_coords_mask].to_numpy(),
        )

    property_type = updated_df.get("Type", pd.Series("h", index=updated_df.index)).astype(str).str.lower()

    updated_df["PropertyAge"] = (sale_year - year_built).clip(lower=0.0, upper=200.0)
    updated_df["RoomsPerBath"] = rooms / bathrooms
    updated_df["BuildingToLandRatio"] = (building_area / landsize).clip(lower=0.0, upper=10.0)
    updated_df["GeoDistCBD"] = geo_distance
    updated_df["IsUnitOrTownhouse"] = property_type.isin(["u", "t"]).astype(float)
    updated_df["HasBuildingAreaInfo"] = building_area.notna().astype(float)
    updated_df["HasYearBuiltInfo"] = year_built.notna().astype(float)
    return updated_df


def compute_iqr_outlier_bounds(
    training_df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 3.0,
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


def cap_outliers_using_bounds(
    dataframe: pd.DataFrame,
    outlier_bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Clip extreme values using precomputed training-data IQR bounds."""
    updated_df = dataframe.copy()
    if not outlier_bounds:
        return updated_df

    for column_name, (lower_bound, upper_bound) in outlier_bounds.items():
        if column_name in updated_df.columns:
            numeric_series = pd.to_numeric(updated_df[column_name], errors="coerce")
            updated_df[column_name] = numeric_series.clip(lower=lower_bound, upper=upper_bound)
    return updated_df


def create_scaler(scaling_method: Literal["standard", "minmax", "none"]):
    """Return the requested scikit-learn scaler or passthrough."""
    if scaling_method == "standard":
        return StandardScaler()
    if scaling_method == "minmax":
        return MinMaxScaler()
    if scaling_method == "none":
        return "passthrough"
    raise ValueError(f"Unsupported scaling strategy: {scaling_method}")


def build_supervised_preprocessor(
    imputation_strategy: Literal["simple", "median_indicator", "knn"] = "median_indicator",
    scaling: Literal["standard", "minmax", "none"] = "standard",
    encoding: Literal["onehot", "ordinal"] = "onehot",
    outlier_bounds: dict[str, tuple[float, float]] | None = None,
    use_feature_engineering: bool = True,
    use_pca: bool = False,
    pca_components: float | int = 0.95,
    feature_selection_k: int | None = None,
    task: Literal["regression", "classification"] = "regression",
) -> Pipeline:
    """Build a leak-free, function-based scikit-learn Pipeline for supervised tasks."""
    numeric_columns = list(RAW_NUMERIC_FEATURES) + list(TIME_DERIVED_FEATURES)
    if use_feature_engineering:
        numeric_columns += list(ENGINEERED_NUMERIC_FEATURES)

    categorical_columns = list(RAW_CATEGORICAL_FEATURES)

    if imputation_strategy == "simple":
        numeric_imputer = SimpleImputer(strategy="median")
    elif imputation_strategy == "median_indicator":
        numeric_imputer = SimpleImputer(strategy="median", add_indicator=True)
    elif imputation_strategy == "knn":
        numeric_imputer = KNNImputer(n_neighbors=5, weights="distance")
    else:
        raise ValueError(f"Unsupported imputation_strategy: {imputation_strategy}")

    numeric_steps: list[tuple[str, object]] = [("imputer", numeric_imputer)]
    scaler = create_scaler(scaling)
    if scaler != "passthrough":
        numeric_steps.append(("scaler", scaler))
    numeric_pipeline = Pipeline(numeric_steps)

    if encoding == "onehot":
        # Built-in min_frequency groups rare categories learned during fit (no custom class needed)
        categorical_encoder = OneHotEncoder(
            min_frequency=40,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
    elif encoding == "ordinal":
        categorical_encoder = OrdinalEncoder(
            min_frequency=40,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")

    categorical_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", categorical_encoder),
    ]
    if encoding == "ordinal" and scaling != "none":
        categorical_steps.append(("scaler", create_scaler(scaling)))
    categorical_pipeline = Pipeline(categorical_steps)

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    pipeline_steps: list[tuple[str, object]] = [
        (
            "feature_engineer",
            FunctionTransformer(
                add_real_estate_features,
                kw_args={"enabled": use_feature_engineering},
                validate=False,
            ),
        ),
        (
            "outlier_capper",
            FunctionTransformer(
                cap_outliers_using_bounds,
                kw_args={"outlier_bounds": outlier_bounds},
                validate=False,
            ),
        ),
        ("column_transformer", column_transformer),
    ]

    if feature_selection_k is not None:
        score_function = f_regression if task == "regression" else f_classif
        pipeline_steps.append(("feature_selector", SelectKBest(score_func=score_function, k=feature_selection_k)))

    if use_pca:
        pipeline_steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))

    return Pipeline(pipeline_steps)


def build_clustering_preprocessor(
    scaling: Literal["standard", "minmax", "none"] = "standard",
    outlier_bounds: dict[str, tuple[float, float]] | None = None,
    use_pca: bool = False,
    pca_components: float | int = 0.95,
) -> Pipeline:
    """Build a clustering preprocessing pipeline using only physical and spatial features."""
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    scaler = create_scaler(scaling)
    if scaler != "passthrough":
        numeric_steps.append(("scaler", scaler))

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), list(CLUSTERING_NUMERIC_FEATURES)),
            ("cat", categorical_pipeline, list(CLUSTERING_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    pipeline_steps: list[tuple[str, object]] = [
        (
            "feature_engineer",
            FunctionTransformer(add_real_estate_features, kw_args={"enabled": True}, validate=False),
        ),
        (
            "outlier_capper",
            FunctionTransformer(
                cap_outliers_using_bounds,
                kw_args={"outlier_bounds": outlier_bounds},
                validate=False,
            ),
        ),
        ("column_transformer", column_transformer),
    ]

    if use_pca:
        pipeline_steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))

    return Pipeline(pipeline_steps)
