
"""Streamlit interface for the trained building energy-load model."""

import joblib
import pandas as pd
import streamlit as st

from src.config import (
    MODEL_PATH,
    FEATURE_COLUMNS,
    DATA_PATH,
)

# --------------------------------------------------
# 1. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Building Energy Load Predictor",
    page_icon="🏢",
    layout="centered",
)

st.title("🏢 Building Energy Load Predictor")

st.write(
    "Estimate heating and cooling loads from a building's "
    "design characteristics."
)

# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


model = get_model()

if model is None:
    st.error(
        "Trained model not found. Run "
        "`python -m src.train` from the project root first."
    )
    st.stop()

# --------------------------------------------------
# 3. Load dataset
# --------------------------------------------------

if not DATA_PATH.exists():
    st.error(
        f"Dataset not found at: {DATA_PATH}"
    )
    st.stop()

try:
    data = pd.read_excel(
        DATA_PATH,
        engine="openpyxl",
    )
except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()

# --------------------------------------------------
# 4. Rename original UCI dataset columns
# --------------------------------------------------

column_mapping = {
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

data.rename(
    columns=column_mapping,
    inplace=True,
)

# --------------------------------------------------
# 5. Validate required features
# --------------------------------------------------

missing_features = [
    column
    for column in FEATURE_COLUMNS
    if column not in data.columns
]

if missing_features:
    st.error(
        f"Dataset is missing required features: {missing_features}"
    )
    st.write("Available columns:", data.columns.tolist())
    st.stop()

# Check for missing or invalid feature values.
data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].apply(
    pd.to_numeric,
    errors="coerce",
)

data = data.dropna(subset=FEATURE_COLUMNS)

if data.empty:
    st.error(
        "The dataset contains no valid rows for the required features."
    )
    st.stop()

# --------------------------------------------------
# 6. Calculate input ranges
# --------------------------------------------------

st.caption(
    "Inputs are constrained to the ranges observed in the dataset."
)

ranges = {
    column: (
        float(data[column].min()),
        float(data[column].max()),
    )
    for column in FEATURE_COLUMNS
}

# --------------------------------------------------
# 7. Building input form
# --------------------------------------------------

with st.form("building_inputs"):

    st.subheader("Building design inputs")

    c1, c2 = st.columns(2)

    values = {}

    numeric_features = [
        ("relative_compactness", "Relative compactness", 0.01),
        ("surface_area", "Surface area", 1.0),
        ("wall_area", "Wall area", 1.0),
        ("roof_area", "Roof area", 1.0),
        ("overall_height", "Overall height", 0.5),
        ("glazing_area", "Glazing area", 0.01),
    ]

    for index, (key, label, step) in enumerate(numeric_features):

        low, high = ranges[key]

        column = c1 if index % 2 == 0 else c2

        # Use a valid median value within the observed range.
        default_value = float(data[key].median())

        values[key] = column.number_input(
            label,
            min_value=low,
            max_value=high,
            value=default_value,
            step=step,
            format="%.3f",
        )

    # Orientation selection
    orientation_values = sorted(
        data["orientation"].dropna().unique().tolist()
    )

    values["orientation"] = c1.selectbox(
        "Orientation",
        orientation_values,
    )

    # Glazing area distribution selection
    glazing_values = sorted(
        data["glazing_area_distribution"].dropna().unique().tolist()
    )

    values["glazing_area_distribution"] = c2.selectbox(
        "Glazing area distribution",
        glazing_values,
    )

    submitted = st.form_submit_button(
        "Predict energy loads",
        type="primary",
    )

# --------------------------------------------------
# 8. Make predictions
# --------------------------------------------------

if submitted:

    # Keep the exact feature order used during training.
    input_df = pd.DataFrame(
        [[values[name] for name in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    try:
        prediction = model.predict(input_df)[0]

        st.subheader("Estimated energy loads")

        a, b = st.columns(2)

        a.metric(
            "Heating load",
            f"{prediction[0]:.2f}",
        )

        b.metric(
            "Cooling load",
            f"{prediction[1]:.2f}",
        )

        st.caption(
            "Predictions are in the target scale supplied by "
            "the UCI Energy Efficiency dataset."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
