from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model_assets import get_asset_path

MODEL_PATH = get_asset_path(
    "best_crop_yield_model.joblib",
    ROOT_DIR / "models" / "crop_yield" / "best_crop_yield_model.joblib",
)

TRAIN_PATH = get_asset_path(
    "train.csv",
    ROOT_DIR / "data" / "processed" / "crop_yield" / "train.csv",
)


# Load trained model
print("Loading AgroVision AI crop-yield model...")

model = joblib.load(MODEL_PATH)
train_df = pd.read_csv(TRAIN_PATH)

print("Model loaded successfully!")


# Available categories and numerical ranges
available_crops = sorted(train_df["Item"].unique())
available_areas = sorted(train_df["Area"].unique())

numeric_columns = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

numeric_min = train_df[numeric_columns].min()
numeric_max = train_df[numeric_columns].max()


def predict_crop_yield(
    area,
    crop,
    year,
    rainfall,
    pesticides,
    temperature,
):
    """Predict crop yield using the trained Random Forest model."""

    if crop not in available_crops:
        raise ValueError(f"Unknown crop: {crop}")

    if year < numeric_min["Year"] or year > numeric_max["Year"]:
        raise ValueError("Year must be between 1990 and 2009 for this test.")

    if rainfall < numeric_min["average_rain_fall_mm_per_year"] or rainfall > numeric_max["average_rain_fall_mm_per_year"]:
        raise ValueError("Rainfall is outside the training data range.")

    if pesticides < numeric_min["pesticides_tonnes"] or pesticides > numeric_max["pesticides_tonnes"]:
        raise ValueError("Pesticide usage is outside the training data range.")

    if temperature < numeric_min["avg_temp"] or temperature > numeric_max["avg_temp"]:
        raise ValueError("Temperature is outside the training data range.")

    input_data = pd.DataFrame([{
        "Area": area,
        "Item": crop,
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": temperature,
    }])

    prediction = model.predict(input_data)[0]

    return float(prediction)


# --------------------------------------------------
# SAMPLE INFERENCE TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_input = {
        "area": "Pakistan",
        "crop": "Wheat",
        "year": 2008,
        "rainfall": 494.0,
        "pesticides": 1200.0,
        "temperature": 20.0,
    }

    print("\nSAMPLE CROP-YIELD PREDICTION")
    print("-" * 45)

    for key, value in sample_input.items():
        print(f"{key}: {value}")

    try:
        predicted_yield = predict_crop_yield(
            area=sample_input["area"],
            crop=sample_input["crop"],
            year=sample_input["year"],
            rainfall=sample_input["rainfall"],
            pesticides=sample_input["pesticides"],
            temperature=sample_input["temperature"],
        )

        print("\nPREDICTION RESULT")
        print("-" * 45)
        print(f"Predicted yield: {predicted_yield:,.2f} hg/ha")
        print(f"Predicted yield: {predicted_yield / 10000:,.2f} tonnes/ha")

    except ValueError as error:
        print(f"\nInput validation error: {error}")
