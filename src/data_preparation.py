
import pandas as pd

from src.config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMNS


def load_data():
    """Load and validate the UCI Energy Efficiency dataset."""

    # Read Excel dataset
    df = pd.read_excel(DATA_PATH, engine="openpyxl")

    # Rename original UCI columns
    rename_columns = {
        "X1": "relative_compactness",
        "X2": "surface_area",
        "X3": "wall_area",
        "X4": "roof_area",
        "X5": "overall_height",
        "X6": "orientation",
        "X7": "glazing_area",
        "X8": "glazing_area_distribution",
        "Y1": "heating_load",
        "Y2": "cooling_load",
    }

    df = df.rename(columns=rename_columns)

    # Validate expected columns
    expected_columns = FEATURE_COLUMNS + TARGET_COLUMNS

    missing = [
        col for col in expected_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}"
        )

    # Keep only required columns
    df = df[expected_columns].copy()

    # Check missing values
    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values.")

    return df
def get_xy(df: pd.DataFrame):
    """Return eight building features and the two continuous target columns."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMNS].copy()
