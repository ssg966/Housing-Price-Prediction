
import streamlit as st
import pandas as pd
import joblib

# Load the trained model and baseline house
model = joblib.load("housing_price_model.pkl")
baseline = joblib.load("housing_defaults.pkl")

# Streamlit page configuration
st.set_page_config(
    page_title="Smart Housing Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# App title
st.title("🏠 Smart Housing Price Prediction")
st.write(
    "Enter the main features of a house to estimate its sale price "
    "using a Machine Learning model."
)

st.divider()

# User input section
st.header("House Features")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider(
        "Overall Quality",
        min_value=1,
        max_value=10,
        value=7
    )

    living_area = st.number_input(
        "Living Area (sq ft)",
        min_value=300,
        max_value=10000,
        value=1500,
        step=50
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1800,
        max_value=2026,
        value=2000
    )

    garage_cars = st.selectbox(
        "Garage Capacity (cars)",
        options=[0, 1, 2, 3, 4],
        index=2
    )

with col2:
    basement_area = st.number_input(
        "Total Basement Area (sq ft)",
        min_value=0,
        max_value=5000,
        value=1000,
        step=50
    )

    full_bath = st.selectbox(
        "Full Bathrooms",
        options=[0, 1, 2, 3, 4],
        index=2
    )

    kitchen_qual = st.selectbox(
        "Kitchen Quality",
        options=["Ex", "Gd", "TA", "Fa", "Po"],
        index=2
    )

    neighborhood = st.selectbox(
        "Neighborhood",
        options=[
            "Blmngtn", "Blueste", "BrDale", "BrkSide",
            "ClearCr", "CollgCr", "Crawfor", "Edwards",
            "Gilbert", "Greens", "GrnHill", "IDOTRR",
            "Landmrk", "MeadowV", "Mitchel", "NAmes",
            "NoRidge", "NPkVill", "NridgHt", "NWAmes",
            "OldTown", "SWISU", "Sawyer", "SawyerW",
            "Somerst", "StoneBr", "Timber", "Veenker"
        ]
    )

st.divider()

# Prediction button
if st.button("Predict House Price", use_container_width=True):

    # Copy the baseline features
    input_data = baseline.copy()

    # Update selected features
    input_data["Overall Qual"] = overall_qual
    input_data["Gr Liv Area"] = living_area
    input_data["Year Built"] = year_built
    input_data["Garage Cars"] = garage_cars
    input_data["Total Bsmt SF"] = basement_area
    input_data["Full Bath"] = full_bath
    input_data["Kitchen Qual"] = kitchen_qual
    input_data["Neighborhood"] = neighborhood

    # Generate prediction
    predicted_price = model.predict(input_data)[0]

    # Display prediction
    st.success("Prediction Completed!")

    st.metric(
        label="Estimated House Sale Price",
        value=f"${predicted_price:,.0f}"
    )

    st.caption(
    "Note: This estimate is based on the selected house features. "
    "Other features use default values from the training dataset. "
    "This prediction is for educational purposes and is not "
    "a professional property appraisal."
)
