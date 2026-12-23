
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf


DATA_DIR = Path("data/processed/plantvillage")
MODEL_PATH = Path("models/best_mobilenetv2_finetuned.keras")
REPORT_DIR = Path("reports/dl_evaluation")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

print("=" * 60)
print("AGROVISION AI - FINE-TUNED MOBILENETV2 EVALUATION")
print("=" * 60)

# Load validation manifest.
val_df = pd.read_csv(DATA_DIR / "validation.csv")

val_paths = val_df["image_path"].astype(str).to_numpy()

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as f:
    class_mapping = json.load(f)

val_labels = val_df["label"].map(
    class_mapping
).to_numpy(dtype=np.int32)

if pd.isna(val_labels).any():
    raise ValueError("Unknown labels found.")

# Recreate validation preprocessing.
def load_image(image_path, label):

    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


val_dataset = tf.data.Dataset.from_tensor_slices(
    (val_paths, val_labels)
)

val_dataset = val_dataset.map(
    load_image,
    num_parallel_calls=2
)

val_dataset = val_dataset.batch(BATCH_SIZE)
val_dataset = val_dataset.prefetch(1)

# Load the saved best fine-tuned model.
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Compile only for evaluation.
model.compile(
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nEvaluating fine-tuned model...")

val_loss, val_accuracy = model.evaluate(
    val_dataset,
    verbose=1
)

results = {
    "validation_loss": float(val_loss),
    "validation_accuracy": float(val_accuracy),
    "validation_images": len(val_df),
    "model": "MobileNetV2 Fine-Tuned"
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORT_DIR / "mobilenetv2_finetuning_metrics.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("FINE-TUNED MODEL EVALUATION RESULTS")
print("=" * 60)

print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {val_accuracy:.4%}")
print("Validation images:", len(val_df))
print("Results saved to:", output_path)
