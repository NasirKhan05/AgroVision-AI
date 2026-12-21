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
MODEL_PATH = Path("models/best_cnn.keras")
REPORT_DIR = Path("reports/dl_evaluation")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16

print("=" * 65)
print("AGROVISION AI - CNN MODEL EVALUATION")
print("=" * 65)


# ==========================================
# 2. LOAD CLASS MAPPING
# ==========================================

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = list(class_mapping.keys())


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

test_df = pd.read_csv(DATA_DIR / "test.csv")

test_paths = test_df["image_path"].astype(str).to_numpy()

test_labels = (
    test_df["label"]
    .map(class_mapping)
    .to_numpy(dtype=np.int32)
)

print("\nTest images:", len(test_paths))
print("Classes:", len(class_names))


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

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


test_dataset = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(BATCH_SIZE)

test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)


# ==========================================
# 5. LOAD BEST CNN MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

print("\nLoaded model:", MODEL_PATH)


# ==========================================
# 6. PREDICT TEST DATA
# ==========================================

print("\nGenerating predictions...")

probabilities = model.predict(
    test_dataset,
    verbose=1
)

predicted_labels = np.argmax(
    probabilities,
    axis=1
)


# ==========================================
# 7. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(
    test_labels,
    predicted_labels
)

precision, recall, macro_f1, _ = precision_recall_fscore_support(
    test_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        test_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )
)

print("\n" + "=" * 65)
print("OVERALL TEST PERFORMANCE")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision:.4f}")
print(f"Macro Recall:       {recall:.4f}")
print(f"Macro F1-score:     {macro_f1:.4f}")
print(f"Weighted F1-score:  {weighted_f1:.4f}")


# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    test_labels,
    predicted_labels,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "cnn_classification_report.csv"
)

print("\nPer-class classification report:")

print(
    classification_report(
        test_labels,
        predicted_labels,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    test_labels,
    predicted_labels,
    labels=np.arange(len(class_names))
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

plt.title("AgroVision AI - CNN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "cnn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 10. SAVE OVERALL METRICS
# ==========================================

metrics = {
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(macro_f1),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "test_images": int(len(test_labels))
}

with open(
    REPORT_DIR / "cnn_test_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)


# ==========================================
# 11. SAVE PREDICTIONS
# ==========================================

results_df = test_df.copy()

results_df["true_label"] = [
    class_names[index] for index in test_labels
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
    REPORT_DIR / "cnn_test_predictions.csv",
    index=False
)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("CNN EVALUATION COMPLETED")
print("=" * 65)

print(f"Test Accuracy: {accuracy:.4%}")
print(f"Macro F1-score: {macro_f1:.4f}")

print("\nSaved evaluation files:")

for filename in [
    "cnn_classification_report.csv",
    "cnn_confusion_matrix.png",
    "cnn_test_metrics.json",
    "cnn_test_predictions.csv"
]:
    print(REPORT_DIR / filename)

print("\nEvaluation completed successfully.")
