"""Central configuration for the Real Estate Price Prediction System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

RAW_DATA_PATH = DATA_RAW_DIR / "Melbourne_housing_FULL.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Binary classification target threshold (AUD): >= $1.25M represents Premium segment (~27.3%)
PREMIUM_PRICE_THRESHOLD = 1_250_000.0

# Melbourne CBD geographic coordinates (latitude, longitude)
MELBOURNE_CBD_COORDS = (-37.8136, 144.9631)

# Columns excluded from supervised & clustering features to prevent leakage or ID memorization
LEAKAGE_COLUMNS = ["Method"]
ID_COLUMNS = ["Address"]
TARGET_REGRESSION = "Price"
TARGET_CLASSIFICATION = "IsPremium"

# Raw feature groups expected at Pre-Listing Appraisal Time
RAW_NUMERIC_FEATURES = [
    "Rooms",
    "Distance",
    "Postcode",
    "Bedroom2",
    "Bathroom",
    "Car",
    "Landsize",
    "BuildingArea",
    "YearBuilt",
    "Lattitude",
    "Longtitude",
    "Propertycount",
]

RAW_CATEGORICAL_FEATURES = [
    "Suburb",
    "Type",
    "SellerG",
    "CouncilArea",
    "Regionname",
]

TIME_DERIVED_FEATURES = ["SaleYear", "SaleMonth", "SaleQuarter"]

ENGINEERED_NUMERIC_FEATURES = [
    "PropertyAge",
    "RoomsPerBath",
    "BuildingToLandRatio",
    "GeoDistCBD",
    "IsUnitOrTownhouse",
    "HasBuildingAreaInfo",
    "HasYearBuiltInfo",
]

# Physical + spatial features strictly used for unsupervised clustering (NO Price/IsPremium)
CLUSTERING_NUMERIC_FEATURES = [
    "Rooms",
    "Distance",
    "Bathroom",
    "Car",
    "Landsize",
    "BuildingArea",
    "PropertyAge",
    "Lattitude",
    "Longtitude",
    "Propertycount",
    "GeoDistCBD",
    "RoomsPerBath",
    "BuildingToLandRatio",
]

CLUSTERING_CATEGORICAL_FEATURES = ["Type", "Regionname"]

# Input validation bounds for live deployment & batch CSV checks
VALIDATION_BOUNDS = {
    "Rooms": (1, 20),
    "Distance": (0.0, 100.0),
    "Postcode": (3000.0, 4000.0),
    "Bedroom2": (0.0, 15.0),
    "Bathroom": (0.0, 12.0),
    "Car": (0.0, 15.0),
    "Landsize": (0.0, 100_000.0),
    "BuildingArea": (1.0, 5_000.0),
    "YearBuilt": (1835.0, 2026.0),
    "Lattitude": (-39.5, -36.5),
    "Longtitude": (143.5, 146.5),
    "Propertycount": (1.0, 30_000.0),
}

PROPERTY_TYPE_LABELS = {
    "h": "House / Cottage / Villa",
    "u": "Unit / Apartment / Duplex",
    "t": "Townhouse",
}
