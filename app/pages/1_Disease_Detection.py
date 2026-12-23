
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR / "models" / "best_mobilenetv2_finetuned.keras"
)

CLASS_MAPPING_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "plantvillage"
    / "class_mapping.json"
)

IMAGE_SIZE = (128, 128)
EXPECTED_CLASSES = 10


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tomato Disease Detection | AgroVision AI",
    page_icon="🍅",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    # Use the same loading configuration as standalone inference.
    model = tf.keras.models.load_model(MODEL_PATH)

    if model.input_shape[-3:] != (128, 128, 3):
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )

    if model.output_shape[-1] != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_CLASSES} output classes, "
            f"but model has {model.output_shape[-1]}."
        )

    return model


# --------------------------------------------------
# LOAD CLASS MAPPING
# --------------------------------------------------

@st.cache_data
def load_class_mapping():
    if not CLASS_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Class mapping file not found: {CLASS_MAPPING_PATH}"
        )

    with open(
        CLASS_MAPPING_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        mapping = json.load(file)

    if not isinstance(mapping, dict):
        raise ValueError("Class mapping must be a JSON dictionary.")

    reverse_mapping = {
        int(index): class_name
        for class_name, index in mapping.items()
    }

    if len(reverse_mapping) != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected {EXPECTED_CLASSES} classes, "
            f"found {len(reverse_mapping)}."
        )

    if set(reverse_mapping.keys()) != set(range(EXPECTED_CLASSES)):
        raise ValueError(
            "Class indices must be consecutive integers from 0 to 9."
        )

    return reverse_mapping


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    """
    Preprocess an image exactly as required by the trained model.

    Steps:
    1. Convert to RGB.
    2. Resize to 128x128.
    3. Convert to float32.
    4. Scale pixels from 0-255 to 0-1.
    5. Add batch dimension.

    The model contains its own Rescaling layer.
    """

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        resample=Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array /= 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# FORMAT CLASS NAMES
# --------------------------------------------------

def format_class_name(class_name):

    name = class_name.replace("Tomato___", "")

    name = name.replace("_", " ")

    name = name.replace(
        "Two spotted spider mite",
        "Two-spotted spider mite"
    )

    return name


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_disease(image, model, reverse_mapping):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    if predictions.shape != (EXPECTED_CLASSES,):
        raise ValueError(
            f"Unexpected prediction shape: {predictions.shape}"
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Model returned invalid prediction values."
        )

    # These are expected to be softmax probabilities.
    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(np.sum(predictions), 1.0, atol=1e-3)
    ):
        raise ValueError(
            "Model output is not a valid probability distribution."
        )

    top_indices = np.argsort(
        predictions
    )[::-1][:3]

    predicted_index = int(top_indices[0])

    predicted_class = reverse_mapping[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    return predicted_class, confidence, predictions, top_indices


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🍅 Tomato Disease Detection")

st.markdown("""
Upload a tomato leaf image and let our fine-tuned
**MobileNetV2 Deep Learning model** analyze it.

The model recognizes **10 tomato leaf categories**.
""")

st.divider()


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

with st.expander("About this AI model"):

    st.write("""
    - **Architecture:** Fine-tuned MobileNetV2
    - **Input size:** 128 × 128 pixels
    - **Output classes:** 10
    - **Official test accuracy:** 92.20%
    - **Dataset:** PlantVillage tomato images
    - **Framework:** TensorFlow / Keras
    """)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image of a tomato leaf."
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)
        image.load()

        left, right = st.columns(2)

        with left:

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Tomato leaf image",
                width="stretch"
            )

        with right:

            st.subheader("Image Information")

            st.write(f"**Filename:** {uploaded_file.name}")

            st.write(
                f"**Dimensions:** "
                f"{image.size[0]} × {image.size[1]}"
            )

            st.write(
                f"**Format:** {image.format or 'Unknown'}"
            )

            st.write(
                f"**Color mode:** {image.mode}"
            )

        st.divider()

        # --------------------------------------------------
        # ANALYZE BUTTON
        # --------------------------------------------------

        if st.button(
            "🔍 Analyze Leaf Image",
            type="primary",
            width="stretch"
        ):

            try:

                with st.spinner(
                    "Loading AI model and analyzing image..."
                ):

                    model = load_model()

                    reverse_mapping = load_class_mapping()

                    predicted_class, confidence, predictions, top_indices = (
                        predict_disease(
                            image,
                            model,
                            reverse_mapping
                        )
                    )

                    display_name = format_class_name(
                        predicted_class
                    )

                # --------------------------------------------------
                # MAIN RESULT
                # --------------------------------------------------

                st.success("Image analysis completed!")

                st.subheader("🎯 Prediction Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Predicted Category",
                        display_name
                    )

                with result_col2:

                    st.metric(
                        "Model Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                st.progress(
                    confidence,
                    text=f"Confidence: {confidence * 100:.2f}%"
                )

                if display_name.lower() == "healthy":

                    st.success(
                        "The model classified this leaf as healthy."
                    )

                else:

                    st.warning(
                        f"The model classified this leaf as: "
                        f"{display_name}"
                    )

                # --------------------------------------------------
                # TOP 3 PREDICTIONS
                # --------------------------------------------------

                st.subheader("📊 Top 3 Predictions")

                top_results = []

                for index in top_indices:

                    index = int(index)

                    class_name = reverse_mapping[index]

                    top_results.append({

                        "Category": format_class_name(
                            class_name
                        ),

                        "Confidence": (
                            f"{predictions[index] * 100:.2f}%"
                        )

                    })

                results_df = pd.DataFrame(top_results)

                st.dataframe(
                    results_df,
                    width="stretch",
                    hide_index=True
                )

                # --------------------------------------------------
                # DISCLAIMER
                # --------------------------------------------------

                st.info("""
                **Important:** This is an educational AI demonstration
                trained on PlantVillage images. Predictions are not a
                professional plant diagnosis or a guarantee of field
                performance. Real-world image conditions and
                environmental differences may affect accuracy.

                A high confidence score does not guarantee that
                the prediction is correct.
                """)

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    except (UnidentifiedImageError, OSError, ValueError) as error:

        st.error(
            f"Unable to open this image: {error}"
        )

else:

    st.info(
        "Upload a tomato leaf image to begin analysis."
    )
