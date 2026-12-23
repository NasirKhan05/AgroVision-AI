
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT_DIR / "data" / "processed" / "crop_yield" / "test.csv"
MODEL_PATH = ROOT_DIR / "models" / "crop_yield" / "best_crop_yield_model.joblib"

REPORT_DIR = ROOT_DIR / "reports" / "ml_evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_PATH = REPORT_DIR / "crop_yield_final_test_predictions.csv"
METRICS_PATH = REPORT_DIR / "crop_yield_final_test_metrics.json"
SUBGROUP_PATH = REPORT_DIR / "crop_yield_final_test_subgroup_metrics.csv"


# --------------------------------------------------
# FEATURES AND TARGET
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


def calculate_metrics(actual, predicted):
    """Calculate regression evaluation metrics."""

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "records": int(len(actual)),
    }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("AGROVISION AI - FINAL CROP YIELD MODEL EVALUATION")
    print("=" * 65)

    # Load test dataset
    test_df = pd.read_csv(TEST_PATH)

    print(f"\nTest records: {len(test_df)}")

    # Load final trained model
    model = joblib.load(MODEL_PATH)

    print("Final Random Forest model loaded successfully.")

    # Prepare features and target
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Generate predictions
    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    # Overall metrics
    overall_metrics = calculate_metrics(y_test, predictions)

    print("\nOVERALL TEST PERFORMANCE")
    print("-" * 45)

    for metric, value in overall_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float)
              else f"{metric}: {value}")

    # Identify known and unseen areas
    # Sudan was absent from the training dataset.
    training_df = pd.read_csv(
        ROOT_DIR / "data" / "processed" / "crop_yield" / "train.csv"
    )

    known_areas = set(training_df["Area"].unique())

    predictions_df = test_df.copy()
    predictions_df["predicted_yield"] = predictions
    predictions_df["absolute_error"] = np.abs(
        y_test.to_numpy() - predictions
    )

    predictions_df["area_group"] = predictions_df["Area"].apply(
        lambda area: (
            "Known Area" if area in known_areas
            else "Unseen Area"
        )
    )

    # Subgroup metrics
    subgroup_results = []

    for group_name, group_df in predictions_df.groupby("area_group"):

        subgroup_metrics = calculate_metrics(
            group_df[TARGET],
            group_df["predicted_yield"],
        )

        subgroup_metrics["area_group"] = group_name
        subgroup_results.append(subgroup_metrics)

    subgroup_df = pd.DataFrame(subgroup_results)

    print("\nKNOWN VS UNSEEN AREA PERFORMANCE")
    print("-" * 65)
    print(subgroup_df.to_string(index=False))

    # Save predictions
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    # Save subgroup metrics
    subgroup_df.to_csv(SUBGROUP_PATH, index=False)

    # Save overall metrics and metadata
    results = {
        "model": "RandomForestRegressor",
        "evaluation_period": "2010-2013",
        "test_records": len(test_df),
        "overall_metrics": overall_metrics,
        "subgroup_metrics": subgroup_results,
        "note": (
            "The test dataset was previously used for exploratory "
            "benchmarking. These results are reported as final "
            "evaluation of the selected refitted model, not as a "
            "completely untouched test result."
        ),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nREPORTS SAVED")
    print("-" * 45)
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Metrics:     {METRICS_PATH}")
    print(f"Subgroups:   {SUBGROUP_PATH}")

    print("\nFinal crop-yield evaluation completed successfully.")


if __name__ == "__main__":
    main()
