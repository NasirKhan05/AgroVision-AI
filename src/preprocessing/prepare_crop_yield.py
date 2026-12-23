
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "crop_yield" / "yield_df.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "crop_yield"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

print("=" * 65)
print("AGROVISION AI - CROP YIELD DATA PREPARATION")
print("=" * 65)

df = pd.read_csv(RAW_PATH)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# Remove unnecessary column
# --------------------------------------------------

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# --------------------------------------------------
# Define features and target
# --------------------------------------------------

FEATURES = [
    "Area",
    "Item",
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

TARGET = "hg/ha_yield"

# --------------------------------------------------
# Basic data validation
# --------------------------------------------------

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected.")

if not (df[required_columns].dtypes != "object").all():
    pass

# --------------------------------------------------
# Temporal train-test split
# --------------------------------------------------

train_df = df[df["Year"] <= 2009].copy()
test_df = df[df["Year"] >= 2010].copy()

# --------------------------------------------------
# Validate split
# --------------------------------------------------

assert train_df["Year"].max() == 2009
assert test_df["Year"].min() == 2010

assert set(train_df["Item"]) == set(test_df["Item"])

# --------------------------------------------------
# Save processed datasets
# --------------------------------------------------

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# Save feature configuration
import json

config = {
    "features": FEATURES,
    "target": TARGET,
    "categorical_features": ["Area", "Item"],
    "numerical_features": [
        "Year",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ],
    "training_years": "1990-2009",
    "testing_years": "2010-2013",
}

with open(OUTPUT_DIR / "feature_config.json", "w") as file:
    json.dump(config, file, indent=4)

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nTRAINING DATA")
print("Rows:", len(train_df))
print("Years:", train_df["Year"].min(), "-", train_df["Year"].max())

print("\nTEST DATA")
print("Rows:", len(test_df))
print("Years:", test_df["Year"].min(), "-", test_df["Year"].max())

print("\nUnseen test areas:")
print(sorted(set(test_df["Area"]) - set(train_df["Area"])))

print("\nSaved files:")
for path in OUTPUT_DIR.iterdir():
    print(path.name)

print("\nData preparation completed successfully.")
