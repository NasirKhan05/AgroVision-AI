
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("data/processed/plantvillage")
MODEL_PATH = Path("models/best_mobilenetv2_finetuned.keras")
REPORT_DIR = Path("reports/dl_evaluation")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("AGROVISION AI - FINE-TUNED MOBILENETV2 VALIDATION")
print("=" * 65)


# ==========================================
# 2. LOAD CLASS MAPPING
# ==========================================

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = list(class_mapping.keys())
num_classes = len(class_names)

print("\nNumber of classes:", num_classes)


# ==========================================
# 3. LOAD VALIDATION DATA
# ==========================================

val_df = pd.read_csv(DATA_DIR / "validation.csv")

val_paths = val_df["image_path"].astype(str).to_numpy()

val_labels = (
    val_df["label"]
    .map(class_mapping)
    .to_numpy(dtype=np.float32)
)

# Validate class labels before conversion.
if not np.isfinite(val_labels).all():
    raise ValueError(
        "Unknown or missing labels found in validation dataset."
    )

val_labels = val_labels.astype(np.int32)

if len(val_paths) != len(val_labels):
    raise ValueError(
        "Validation image paths and labels have different lengths."
    )

print("\nValidation images:", len(val_paths))
print("Classes:", num_classes)


# ==========================================
# 4. PREPROCESS IMAGES
# ==========================================

def load_image(image_path, label):

    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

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


# ==========================================
# 5. LOAD BEST FINE-TUNED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Fine-tuned model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("\nLoaded model:", MODEL_PATH)

# Validate model output dimensions.
if model.output_shape[-1] != num_classes:
    raise ValueError(
        "Model output classes do not match dataset classes."
    )


# ==========================================
# 6. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating fine-tuned validation predictions...")

probabilities = model.predict(
    val_dataset,
    verbose=1
)

predicted_labels = np.argmax(
    probabilities,
    axis=1
)

if len(predicted_labels) != len(val_labels):
    raise ValueError(
        "Prediction count does not match validation labels."
    )


# ==========================================
# 7. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(
    val_labels,
    predicted_labels
)

precision, recall, macro_f1, _ = (
    precision_recall_fscore_support(
        val_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        val_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )
)

print("\n" + "=" * 65)
print("FINE-TUNED MOBILENETV2 VALIDATION PERFORMANCE")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision:.4f}")
print(f"Macro Recall:       {recall:.4f}")
print(f"Macro F1-score:     {macro_f1:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall:    {weighted_recall:.4f}")
print(f"Weighted F1-score:  {weighted_f1:.4f}")


# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    val_labels,
    predicted_labels,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "mobilenetv2_finetuned_validation_report.csv"
)

print("\nPer-class classification report:")

print(
    classification_report(
        val_labels,
        predicted_labels,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    val_labels,
    predicted_labels,
    labels=np.arange(num_classes)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(14, 12))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

plt.title(
    "AgroVision AI - Fine-Tuned MobileNetV2 Validation Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "mobilenetv2_finetuned_validation_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 10. SAVE METRICS
# ==========================================

metrics = {
    "model": "MobileNetV2 Fine-Tuned",
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(macro_f1),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "validation_images": int(len(val_labels)),
    "num_classes": int(num_classes)
}

with open(
    REPORT_DIR / "mobilenetv2_finetuned_validation_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)


# ==========================================
# 11. SAVE PREDICTIONS
# ==========================================

results_df = val_df.copy()

results_df["true_label"] = [
    class_names[index] for index in val_labels
]

results_df["predicted_label"] = [
    class_names[index] for index in predicted_labels
]

results_df["correct"] = (
    results_df["true_label"] ==
    results_df["predicted_label"]
)

results_df["confidence"] = np.max(
    probabilities,
    axis=1
)

results_df.to_csv(
    REPORT_DIR / "mobilenetv2_finetuned_validation_predictions.csv",
    index=False
)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("FINE-TUNED VALIDATION EVALUATION COMPLETED")
print("=" * 65)

print(f"Validation accuracy: {accuracy:.4%}")
print(f"Macro F1-score:      {macro_f1:.4f}")
print(f"Weighted F1-score:   {weighted_f1:.4f}")

print("\nGenerated evaluation files:")

print("- mobilenetv2_finetuned_validation_report.csv")
print("- mobilenetv2_finetuned_validation_confusion_matrix.png")
print("- mobilenetv2_finetuned_validation_metrics.json")
print("- mobilenetv2_finetuned_validation_predictions.csv")

print("\nAll evaluation reports saved successfully.")
