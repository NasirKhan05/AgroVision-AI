
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "crop_yield"
REPORT_DIR = ROOT / "reports" / "ml_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv(DATA_DIR / "train.csv")

train_df = df[df["Year"] <= 2006].copy()
val_df = df[df["Year"] >= 2007].copy()

CATEGORICAL = ["Area", "Item"]

NUMERICAL = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

FEATURES = CATEGORICAL + NUMERICAL
TARGET = "hg/ha_yield"

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

print("=" * 70)
print("AGROVISION AI - CROP YIELD VALIDATION")
print("=" * 70)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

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
    ("categorical", categorical_pipeline, CATEGORICAL),
    ("numerical", numerical_pipeline, NUMERICAL),
])

# ==================================================
# MODELS
# ==================================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        loss="huber",
        random_state=42,
    ),
}

# ==================================================
# TRAIN AND VALIDATE
# ==================================================

results = []
prediction_results = []

for name, model in models.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    mse = mean_squared_error(y_val, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    })

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Save validation predictions
    for actual, predicted in zip(y_val, predictions):
        prediction_results.append({
            "Model": name,
            "Actual_Yield": actual,
            "Predicted_Yield": predicted,
            "Absolute_Error": abs(actual - predicted),
        })

# ==================================================
# COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True,
)

print("\n" + "=" * 70)
print("VALIDATION MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# ==================================================
# SAVE REPORTS
# ==================================================

results_df.to_csv(
    REPORT_DIR / "crop_yield_validation_comparison.csv",
    index=False,
)

predictions_df = pd.DataFrame(prediction_results)

predictions_df.to_csv(
    REPORT_DIR / "crop_yield_validation_predictions.csv",
    index=False,
)

best_model = results_df.iloc[0]

print("\nBest validation model:", best_model["Model"])
print("Best validation RMSE:", round(best_model["RMSE"], 4))

print("\nSaved:")
print("crop_yield_validation_comparison.csv")
print("crop_yield_validation_predictions.csv")

print("\nValidation completed successfully.")
