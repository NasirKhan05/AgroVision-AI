
from pathlib import Path
import sys

import streamlit as st


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Crop Yield Prediction | AgroVision AI",
    page_icon="🌾",
    layout="wide",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 750;
        color: #2E7D32;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #777777;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .result-card {
        background: linear-gradient(135deg, #E8F5E9, #F1F8E9);
        padding: 24px;
        border-radius: 14px;
        border-left: 5px solid #2E7D32;
        margin-top: 15px;
    }

    .result-label {
        color: #456B49;
        font-size: 1rem;
    }

    .result-value {
        color: #1B5E20;
        font-size: 2rem;
        font-weight: 750;
    }

    .small-note {
        color: #777777;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD PREDICTION FUNCTION
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    from src.ml.predict_crop_yield import (
        predict_crop_yield,
        available_crops,
        available_areas,
        numeric_min,
        numeric_max,
    )

    return (
        predict_crop_yield,
        available_crops,
        available_areas,
        numeric_min,
        numeric_max,
    )


try:
    (
        predict_crop_yield,
        available_crops,
        available_areas,
        numeric_min,
        numeric_max,
    ) = load_predictor()

except Exception as error:
    st.error(f"Unable to load crop-yield model: {error}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🌾 Crop Yield Prediction</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Predict agricultural crop yield using machine learning '
    'and environmental information.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("ML Algorithm", "Random Forest")

with col2:
    st.metric("Training Samples", "23,233")

with col3:
    st.metric("Validation R²", "96.59%")


st.divider()


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.subheader("Enter Agricultural Information")

st.caption(
    "Select the crop and location, then provide the environmental "
    "conditions for your prediction."
)

with st.form("crop_yield_form"):

    col1, col2 = st.columns(2)

    with col1:

        area = st.selectbox(
            "Country / Area",
            options=available_areas,
            help="Select an area represented in the training dataset.",
        )

        crop = st.selectbox(
            "Crop",
            options=available_crops,
        )

        year = st.number_input(
            "Year",
            min_value=int(numeric_min["Year"]),
            max_value=int(numeric_max["Year"]),
            value=2008,
            step=1,
        )

    with col2:

        rainfall = st.number_input(
            "Average Annual Rainfall (mm)",
            min_value=float(numeric_min["average_rain_fall_mm_per_year"]),
            max_value=float(numeric_max["average_rain_fall_mm_per_year"]),
            value=494.0,
            step=1.0,
        )

        pesticides = st.number_input(
            "Pesticide Usage (tonnes)",
            min_value=float(numeric_min["pesticides_tonnes"]),
            max_value=float(numeric_max["pesticides_tonnes"]),
            value=1200.0,
            step=10.0,
        )

        temperature = st.number_input(
            "Average Temperature (°C)",
            min_value=float(numeric_min["avg_temp"]),
            max_value=float(numeric_max["avg_temp"]),
            value=20.0,
            step=0.1,
        )

    submitted = st.form_submit_button(
        "🌱 Predict Crop Yield",
        type="primary",
        width="stretch",
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    try:

        prediction = predict_crop_yield(
            area=area,
            crop=crop,
            year=int(year),
            rainfall=float(rainfall),
            pesticides=float(pesticides),
            temperature=float(temperature),
        )

        if prediction < 0:
            st.error(
                "The model returned a negative yield. "
                "Please review the input values."
            )

        else:

            tonnes_per_hectare = prediction / 10000

            st.success("Crop yield prediction completed!")

            st.subheader("Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Predicted Crop Yield
                        </div>
                        <div class="result-value">
                            {prediction:,.2f}
                        </div>
                        <div class="small-note">hg/ha</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with result_col2:

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Yield in Tonnes
                        </div>
                        <div class="result-value">
                            {tonnes_per_hectare:,.2f}
                        </div>
                        <div class="small-note">tonnes/ha</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.divider()

            st.subheader("Input Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            summary_col1.write(f"**Area:** {area}")
            summary_col2.write(f"**Crop:** {crop}")
            summary_col3.write(f"**Year:** {year}")

            summary_col1.write(f"**Rainfall:** {rainfall:,.1f} mm")
            summary_col2.write(f"**Pesticides:** {pesticides:,.1f} tonnes")
            summary_col3.write(f"**Temperature:** {temperature:.1f} °C")

            st.info(
                "This is a machine-learning estimate based on historical "
                "training data. Actual agricultural yield can differ due "
                "to soil quality, farming practices, weather variation, "
                "and other factors."
            )

    except ValueError as error:

        st.error(f"Input validation error: {error}")

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# MODEL LIMITATIONS
# --------------------------------------------------

st.divider()

with st.expander("About this model and its limitations"):

    st.write(
        """
        **Algorithm:** Random Forest Regressor

        **Training period:** 1990–2009

        **Training samples:** 23,233

        **Target variable:** hg/ha_yield

        **Features:** Area, crop, year, annual rainfall,
        pesticide usage, and average temperature.

        **Validation R²:** 0.9659

        The model was trained on historical data. Its predictions
        outside the training period, for unseen locations, or under
        substantially different agricultural conditions may be less
        reliable.
        """
    )

    st.warning(
        "The model's training data ends in 2009. Predictions should "
        "not be interpreted as verified current agricultural forecasts."
    )
