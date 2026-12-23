
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "crop_yield"
MODEL_DIR = ROOT / "models" / "crop_yield"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# LOAD TRAINING DATA
# ==================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")

print("=" * 65)
print("AGROVISION AI - FINAL CROP YIELD MODEL TRAINING")
print("=" * 65)

print("\nTraining records:", len(train_df))

# ==================================================
# FEATURES AND TARGET
# ==================================================

categorical_features = ["Area", "Item"]

numerical_features = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

features = categorical_features + numerical_features
target = "hg/ha_yield"

X_train = train_df[features]
y_train = train_df[target]

# ==================================================
# PREPROCESSING
# ==================================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )),
])

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, categorical_features),
    ("numerical", numerical_pipeline, numerical_features),
])

# ==================================================
# RANDOM FOREST MODEL
# ==================================================

random_forest = RandomForestRegressor(
    n_estimators=150,
    max_depth=25,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
)

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", random_forest),
])

# ==================================================
# TRAIN FINAL MODEL
# ==================================================

print("\nTraining final Random Forest model...")

final_pipeline.fit(X_train, y_train)

print("Training completed.")

# ==================================================
# SAVE MODEL
# ==================================================

model_path = MODEL_DIR / "best_crop_yield_model.joblib"

joblib.dump(final_pipeline, model_path)

# ==================================================
# SAVE MODEL METADATA
# ==================================================

metadata = {
    "model_name": "Random Forest Regressor",
    "training_samples": len(train_df),
    "training_period": "1990-2009",
    "features": features,
    "target": target,
    "parameters": {
        "n_estimators": 150,
        "max_depth": 25,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
    },
    "validation_results": {
        "MAE": 8707.0618,
        "RMSE": 17000.0010,
        "R2": 0.9659,
    },
}

metadata_path = MODEL_DIR / "model_metadata.json"

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

print("\nSaved model:", model_path)
print("Saved metadata:", metadata_path)

print("\nFinal model training completed successfully.")
