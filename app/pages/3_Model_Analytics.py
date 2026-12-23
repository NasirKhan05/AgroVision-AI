
from pathlib import Path

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==================================================
# PROJECT PATHS
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DL_REPORTS = ROOT_DIR / "reports" / "dl_evaluation"
ML_REPORTS = ROOT_DIR / "reports" / "ml_evaluation"


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Model Analytics | AgroVision AI",
    page_icon="📊",
    layout="wide",
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>
    .analytics-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #2E7D32;
        margin-bottom: 0.2rem;
    }

    .analytics-subtitle {
        color: #777777;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        color: #2E7D32;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def report_exists(path):
    if not path.exists():
        st.warning(f"Report not found: {path.name}")
        return False
    return True


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="analytics-title">📊 Model Analytics</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="analytics-subtitle">'
    'Performance evaluation, model comparison, and prediction analysis '
    'for AgroVision AI.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ==================================================
# LOAD EVALUATION REPORTS
# ==================================================

cnn_metrics_path = DL_REPORTS / "cnn_test_metrics.json"

mobilenet_metrics_path = (
    DL_REPORTS / "mobilenetv2_finetuned_test_metrics.json"
)

crop_metrics_path = (
    ML_REPORTS / "crop_yield_final_test_metrics.json"
)

crop_predictions_path = (
    ML_REPORTS / "crop_yield_final_test_predictions.csv"
)

crop_subgroup_path = (
    ML_REPORTS / "crop_yield_final_test_subgroup_metrics.csv"
)

classification_path = (
    DL_REPORTS / "mobilenetv2_finetuned_test_report.csv"
)

confusion_matrix_path = (
    DL_REPORTS / "mobilenetv2_finetuned_test_confusion_matrix.png"
)

required_paths = [
    cnn_metrics_path,
    mobilenet_metrics_path,
    crop_metrics_path,
    crop_predictions_path,
    crop_subgroup_path,
    classification_path,
]

if not all(report_exists(path) for path in required_paths):
    st.error("Some evaluation reports are missing. Check your reports folders.")
    st.stop()


try:
    cnn_metrics = load_json(cnn_metrics_path)
    mobilenet_metrics = load_json(mobilenet_metrics_path)
    crop_metrics = load_json(crop_metrics_path)

    crop_predictions = load_csv(crop_predictions_path)
    crop_subgroups = load_csv(crop_subgroup_path)

    classification_report = load_csv(
        classification_path,
        )

except Exception as error:
    st.error(f"Unable to load evaluation reports: {error}")
    st.stop()


# ==================================================
# OVERVIEW METRICS
# ==================================================

st.subheader("Project Performance Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Disease Model Accuracy",
        f"{mobilenet_metrics['accuracy'] * 100:.2f}%",
    )

with col2:
    st.metric(
        "Disease Macro F1",
        f"{mobilenet_metrics['macro_f1'] * 100:.2f}%",
    )

with col3:
    st.metric(
        "Crop Yield R²",
        f"{crop_metrics['overall_metrics']['R2']:.4f}",
    )

with col4:
    st.metric(
        "Total Evaluation Samples",
        f"{mobilenet_metrics['test_images'] + crop_metrics['test_records']:,}",
    )

st.caption(
    "Disease metrics use 3,639 test images. Crop-yield metrics use "
    "5,009 test records. These are separate evaluation datasets."
)

st.divider()


# ==================================================
# DEEP LEARNING ANALYTICS
# ==================================================

st.markdown(
    '<h2 class="section-title">🧠 Deep Learning — Disease Detection</h2>',
    unsafe_allow_html=True,
)

st.write(
    "Comparison of the custom CNN and fine-tuned MobileNetV2 "
    "on the tomato disease test dataset."
)


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

comparison_df = pd.DataFrame({
    "Model": [
        "Custom CNN",
        "Fine-tuned MobileNetV2",
    ],
    "Accuracy": [
        cnn_metrics["accuracy"] * 100,
        mobilenet_metrics["accuracy"] * 100,
    ],
    "Macro F1": [
        cnn_metrics["macro_f1"] * 100,
        mobilenet_metrics["macro_f1"] * 100,
    ],
    "Macro Precision": [
        cnn_metrics["macro_precision"] * 100,
        mobilenet_metrics["macro_precision"] * 100,
    ],
    "Macro Recall": [
        cnn_metrics["macro_recall"] * 100,
        mobilenet_metrics["macro_recall"] * 100,
    ],
})

col1, col2 = st.columns(2)

with col1:

    st.markdown("#### Test Accuracy Comparison")

    fig = px.bar(
        comparison_df,
        x="Model",
        y="Accuracy",
        text_auto=".2f",
        color="Model",
        title="Test Accuracy (%)",
    )

    fig.update_layout(
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        yaxis_range=[0, 100],
        showlegend=False,
    )

    st.plotly_chart(fig, width="stretch")

with col2:

    st.markdown("#### Macro F1 Comparison")

    fig = px.bar(
        comparison_df,
        x="Model",
        y="Macro F1",
        text_auto=".2f",
        color="Model",
        title="Macro F1 Score (%)",
    )

    fig.update_layout(
        yaxis_title="Macro F1 (%)",
        xaxis_title="",
        yaxis_range=[0, 100],
        showlegend=False,
    )

    st.plotly_chart(fig, width="stretch")


st.markdown("#### Detailed Model Comparison")

display_comparison = comparison_df.copy()

for column in [
    "Accuracy",
    "Macro F1",
    "Macro Precision",
    "Macro Recall",
]:
    display_comparison[column] = (
        display_comparison[column].map(lambda x: f"{x:.2f}%")
    )

st.dataframe(
    display_comparison,
    hide_index=True,
    width="stretch",
)

st.success(
    f"Fine-tuned MobileNetV2 achieved "
    f"{(mobilenet_metrics['accuracy'] - cnn_metrics['accuracy']) * 100:.2f} "
    "percentage points higher test accuracy than the custom CNN."
)


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

st.divider()

st.markdown("#### Tomato Disease Classification Report")

class_report = classification_report.copy()

if "precision" not in class_report.columns:
    st.warning("Classification report has an unexpected format.")

else:

    class_report = class_report[
        ~class_report.iloc[:, 0].astype(str).str.contains(
            "avg",
            case=False,
            na=False,
        )
    ].copy()

    class_report = class_report[
        class_report.iloc[:, 0].astype(str).str.startswith("Tomato___")
    ].copy()

    class_report["Disease"] = (
        class_report.iloc[:, 0]
        .astype(str)
        .str.replace("Tomato___", "", regex=False)
        .str.replace("_", " ")
    )

    class_report = class_report.rename(
        columns={
            "precision": "Precision",
            "recall": "Recall",
            "f1-score": "F1 Score",
            "support": "Test Images",
        }
    )

    class_report["Precision"] *= 100
    class_report["Recall"] *= 100
    class_report["F1 Score"] *= 100

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            class_report,
            x="Disease",
            y=["Precision", "Recall", "F1 Score"],
            barmode="group",
            title="Per-Class Classification Performance",
        )

        fig.update_layout(
            yaxis_title="Score (%)",
            xaxis_title="Disease Class",
            yaxis_range=[0, 105],
        )

        fig.update_xaxes(tickangle=-35)

        st.plotly_chart(fig, width="stretch")

    with col2:

        fig = px.bar(
            class_report,
            x="Disease",
            y="Test Images",
            title="Test Images per Disease Class",
            text_auto=True,
        )

        fig.update_layout(
            xaxis_title="Disease Class",
            yaxis_title="Number of Images",
        )

        fig.update_xaxes(tickangle=-35)

        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        class_report[
            [
                "Disease",
                "Precision",
                "Recall",
                "F1 Score",
                "Test Images",
            ]
        ].round(2),
        hide_index=True,
        width="stretch",
    )


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

st.divider()

st.markdown("#### Fine-tuned MobileNetV2 Confusion Matrix")

if confusion_matrix_path.exists():

    st.image(
        str(confusion_matrix_path),
        caption="Fine-tuned MobileNetV2 — Test Confusion Matrix",
        width="stretch",
    )

else:
    st.warning("Confusion matrix image is not available.")


# --------------------------------------------------
# TRAINING HISTORY
# --------------------------------------------------

st.divider()

st.markdown("#### Training History")

history_path = (
    DL_REPORTS / "mobilenetv2_finetuning_history.csv"
)

if history_path.exists():

    history_df = load_csv(history_path)

    st.write("Fine-tuning training history")

    st.dataframe(
        history_df,
        hide_index=True,
        width="stretch",
    )

else:
    st.info("Fine-tuning history is not available.")


# ==================================================
# MACHINE LEARNING ANALYTICS
# ==================================================

st.divider()

st.markdown(
    '<h2 class="section-title">🌾 Machine Learning — Crop Yield Prediction</h2>',
    unsafe_allow_html=True,
)

st.write(
    "Analysis of the Random Forest crop-yield model "
    "using its saved test predictions."
)


# --------------------------------------------------
# CROP YIELD PERFORMANCE
# --------------------------------------------------

overall = crop_metrics["overall_metrics"]

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Test R²",
        f"{overall['R2']:.4f}",
    )

with col2:
    st.metric(
        "Test MAE",
        f"{overall['MAE']:,.2f} hg/ha",
    )

with col3:
    st.metric(
        "Test RMSE",
        f"{overall['RMSE']:,.2f} hg/ha",
    )

with col4:
    st.metric(
        "Test Records",
        f"{overall['records']:,}",
    )


st.caption(
    f"Evaluation period: {crop_metrics['evaluation_period']}"
)


# --------------------------------------------------
# ACTUAL VS PREDICTED
# --------------------------------------------------

st.divider()

st.markdown("#### Actual vs Predicted Crop Yield")

if not {
    "hg/ha_yield",
    "predicted_yield",
}.issubset(crop_predictions.columns):

    st.warning("Actual or predicted yield columns are missing.")

else:

    plot_df = crop_predictions[
        ["hg/ha_yield", "predicted_yield"]
    ].dropna()

    # Sample for a more responsive interactive chart.
    if len(plot_df) > 2000:
        plot_df = plot_df.sample(
            n=2000,
            random_state=42,
        )

    fig = px.scatter(
        plot_df,
        x="hg/ha_yield",
        y="predicted_yield",
        opacity=0.55,
        title="Actual vs Predicted Yield (Sample of Test Records)",
        labels={
            "hg/ha_yield": "Actual Yield (hg/ha)",
            "predicted_yield": "Predicted Yield (hg/ha)",
        },
    )

    max_value = max(
        plot_df["hg/ha_yield"].max(),
        plot_df["predicted_yield"].max(),
    )

    fig.add_trace(
        go.Scatter(
            x=[0, max_value],
            y=[0, max_value],
            mode="lines",
            name="Perfect Prediction",
            line=dict(dash="dash"),
        )
    )

    fig.update_layout(
        xaxis_title="Actual Yield (hg/ha)",
        yaxis_title="Predicted Yield (hg/ha)",
    )

    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# PREDICTION ERROR DISTRIBUTION
# --------------------------------------------------

st.divider()

st.markdown("#### Prediction Error Distribution")

if "absolute_error" in crop_predictions.columns:

    error_df = crop_predictions[["absolute_error"]].dropna()

    fig = px.histogram(
        error_df,
        x="absolute_error",
        nbins=50,
        title="Absolute Prediction Error Distribution",
        labels={
            "absolute_error": "Absolute Error (hg/ha)",
        },
    )

    fig.update_layout(
        xaxis_title="Absolute Error (hg/ha)",
        yaxis_title="Number of Records",
    )

    st.plotly_chart(fig, width="stretch")

else:
    st.warning("Absolute error column is missing.")


# --------------------------------------------------
# KNOWN VS UNSEEN AREA
# --------------------------------------------------

st.divider()

st.markdown("#### Known vs Unseen Area Performance")

if not crop_subgroups.empty:

    subgroup_display = crop_subgroups.copy()

    st.dataframe(
        subgroup_display.round(4),
        hide_index=True,
        width="stretch",
    )

    fig = px.bar(
        subgroup_display,
        x="area_group",
        y="MAE",
        color="area_group",
        text_auto=".2f",
        title="Mean Absolute Error by Area Group",
    )

    fig.update_layout(
        xaxis_title="Area Group",
        yaxis_title="MAE (hg/ha)",
        showlegend=False,
    )

    st.plotly_chart(fig, width="stretch")

    st.warning(
        "The unseen-area group contains only 28 Sudan test records. "
        "Its metrics are based on a small sample and should be interpreted cautiously."
    )


# ==================================================
# PROJECT LIMITATIONS
# ==================================================

st.divider()

st.subheader("⚠️ Evaluation Notes and Limitations")

with st.expander("Deep Learning limitations"):

    st.write(
        """
        - The disease classifier recognizes 10 tomato disease classes.
        - It was trained using PlantVillage images.
        - Real-world photographs can differ from training images.
        - High confidence does not guarantee a correct diagnosis.
        - Early blight and Target Spot were among the weaker classes.
        """
    )

with st.expander("Crop Yield limitations"):

    st.write(
        """
        - Crop-yield training data covers 1990–2009.
        - The test evaluation covers 2010–2013.
        - Unseen geographical areas have weaker predictive performance.
        - The test dataset was previously used during exploratory
          model benchmarking, so it is not a completely untouched test set.
        - Predictions are estimates, not guaranteed agricultural outcomes.
        """
    )


st.success(
    "AgroVision AI model analytics loaded successfully."
)
