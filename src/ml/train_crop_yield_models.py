
from pathlib import Path
import json

import joblib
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
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "crop_yield"
MODEL_DIR = PROJECT_ROOT / "models" / "crop_yield"
REPORT_DIR = PROJECT_ROOT / "reports" / "ml_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

# ==================================================
# CONFIGURATION
# ==================================================

CATEGORICAL_FEATURES = ["Area", "Item"]

NUMERICAL_FEATURES = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "hg/ha_yield"

# ==================================================
# LOAD DATA
# ==================================================

print("=" * 70)
print("AGROVISION AI - CROP YIELD ML MODEL TRAINING")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", FEATURES)

# ==================================================
# PREPROCESSING PIPELINE
# ==================================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ),
    ),
])

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
])

# ==================================================
# DEFINE MODELS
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
# TRAIN AND EVALUATE
# ==================================================

results = []
trained_models = {}

known_area_mask = ~X_test["Area"].isin(
    set(X_test["Area"]) - set(X_train["Area"])
)

unseen_area_mask = ~X_test["Area"].isin(X_train["Area"])

for name, model in models.items():

    print("\n" + "=" * 70)
    print("Training:", name)
    print("=" * 70)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # Overall metrics
    metrics = {
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
    }

    results.append(metrics)

    # Known-area metrics
    known_mask = X_test["Area"].isin(X_train["Area"].unique())

    known_mae = mean_absolute_error(
        y_test[known_mask],
        predictions[known_mask],
    )

    known_rmse = np.sqrt(
        mean_squared_error(
            y_test[known_mask],
            predictions[known_mask],
        )
    )

    # Unseen-area metrics
    unseen_mae = None
    unseen_rmse = None

    if unseen_area_mask.any():

        unseen_mae = mean_absolute_error(
            y_test[unseen_area_mask],
            predictions[unseen_area_mask],
        )

        unseen_rmse = np.sqrt(
            mean_squared_error(
                y_test[unseen_area_mask],
                predictions[unseen_area_mask],
            )
        )

    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"R2:   {metrics['R2']:.4f}")
    print(f"Known-area MAE: {known_mae:.4f}")

    if unseen_mae is not None:
        print(f"Unseen-area MAE: {unseen_mae:.4f}")

    # Save trained pipeline
    model_filename = name.lower().replace(" ", "_") + ".joblib"

    model_path = MODEL_DIR / model_filename

    joblib.dump(pipeline, model_path)

    trained_models[name] = pipeline

# ==================================================
# MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True,
)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# Save comparison report
results_df.to_csv(
    REPORT_DIR / "crop_yield_model_comparison.csv",
    index=False,
)

# ==================================================
# SAVE BEST MODEL
# ==================================================

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_crop_yield_model.joblib",
)

best_info = {
    "best_model": best_model_name,
    "selection_metric": "RMSE",
    "test_period": "2010-2013",
    "training_period": "1990-2009",
    "test_samples": len(X_test),
    "metrics": results_df.iloc[0].to_dict(),
}

with open(
    REPORT_DIR / "best_crop_yield_model.json",
    "w",
) as file:
    json.dump(best_info, file, indent=4)

# ==================================================
# SAVE PREDICTIONS
# ==================================================

prediction_df = test_df[
    ["Area", "Item", "Year", TARGET]
].copy()

prediction_df["Predicted_Yield"] = best_model.predict(X_test)

prediction_df["Absolute_Error"] = abs(
    prediction_df[TARGET] - prediction_df["Predicted_Yield"]
)

prediction_df.to_csv(
    REPORT_DIR / "best_crop_yield_predictions.csv",
    index=False,
)

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print("Best model:", best_model_name)
print("Saved models:", MODEL_DIR)
print("Saved reports:", REPORT_DIR)
