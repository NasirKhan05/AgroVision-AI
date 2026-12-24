from pathlib import Path
import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model_assets import get_asset_path

MODEL_PATH = get_asset_path(
    "best_mobilenetv2_finetuned.keras",
    ROOT_DIR / "models" / "best_mobilenetv2_finetuned.keras",
)

CLASS_MAPPING_PATH = get_asset_path(
    "class_mapping.json",
    ROOT_DIR / "data" / "processed" / "plantvillage" / "class_mapping.json",
)

IMAGE_SIZE = (128, 128)


# --------------------------------------------------
# LOAD MODEL AND CLASS MAPPING
# --------------------------------------------------

print("Loading AgroVision AI tomato disease model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

# Reverse mapping: index -> class name
class_names = {
    index: name.replace("Tomato___", "").replace("_", " ")
    for name, index in class_mapping.items()
}

print("Model loaded successfully!")
print(f"Number of classes: {len(class_names)}")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_path):
    """Load and preprocess a tomato leaf image."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    # Convert pixel values from [0, 255] to [0, 1].
    # The model's internal Rescaling layer handles [-1, 1].
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# DISEASE PREDICTION
# --------------------------------------------------

def predict_disease(image_path):

    image_array = preprocess_image(image_path)

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_class = class_names[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100

    # Top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "class": class_names[int(index)],
            "confidence": float(probabilities[index]) * 100
        })

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top_predictions": top_predictions
    }


# --------------------------------------------------
# RUN INFERENCE
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("\nUsage:")
        print(
            "python src/dl/predict_tomato_disease.py "
            "<image_path>"
        )
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = predict_disease(image_path)

        print("\nTOMATO DISEASE PREDICTION")
        print("=" * 50)

        print(
            f"Predicted class: "
            f"{result['predicted_class']}"
        )

        print(
            f"Confidence: "
            f"{result['confidence']:.2f}%"
        )

        print("\nTOP 3 PREDICTIONS")
        print("-" * 50)

        for item in result["top_predictions"]:
            print(
                f"{item['class']}: "
                f"{item['confidence']:.2f}%"
            )

        print("\nInference completed successfully.")

    except Exception as error:
        print(f"\nPrediction failed: {error}")
        sys.exit(1)
