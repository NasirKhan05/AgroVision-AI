from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_DIR = Path("data/processed/plantvillage")
OUTPUT_DIR = Path("reports/dl_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
SEED = 42

print("=" * 65)
print("AGROVISION AI - TENSORFLOW INPUT PIPELINE")
print("=" * 65)

# --------------------------------------------------
# 2. Load class mapping and CSV manifests
# --------------------------------------------------

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = list(class_mapping.keys())
num_classes = len(class_names)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nDataset manifests loaded.")
print("Number of classes:", num_classes)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

# Convert class names to numeric labels
train_labels = train_df["label"].map(class_mapping).to_numpy(dtype=np.int32)
val_labels = val_df["label"].map(class_mapping).to_numpy(dtype=np.int32)
test_labels = test_df["label"].map(class_mapping).to_numpy(dtype=np.int32)

train_paths = train_df["image_path"].astype(str).to_numpy()
val_paths = val_df["image_path"].astype(str).to_numpy()
test_paths = test_df["image_path"].astype(str).to_numpy()

# --------------------------------------------------
# 3. Image preprocessing function
# --------------------------------------------------

def load_and_preprocess_image(image_path, label):
    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    # Convert pixel values from 0-255 to 0-1
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# --------------------------------------------------
# 4. Create TensorFlow datasets
# --------------------------------------------------

def create_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(paths), 2048),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_dataset = create_dataset(
    train_paths,
    train_labels,
    training=True
)

validation_dataset = create_dataset(
    val_paths,
    val_labels
)

test_dataset = create_dataset(
    test_paths,
    test_labels
)

# --------------------------------------------------
# 5. Calculate class weights
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=train_labels
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in enumerate(weights)
}

with open(
    OUTPUT_DIR / "class_weights.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(class_weights, file, indent=4)

# --------------------------------------------------
# 6. Inspect one batch
# --------------------------------------------------

print("\nChecking training batch...")

for images, labels in train_dataset.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Minimum pixel value:", float(tf.reduce_min(images)))
    print("Maximum pixel value:", float(tf.reduce_max(images)))

    print("\nFirst five labels:")
    print(labels[:5].numpy())

# --------------------------------------------------
# 7. Display class weights
# --------------------------------------------------

print("\nClass weights:")

for class_name, class_id in class_mapping.items():
    print(f"{class_name}: {class_weights[class_id]:.4f}")

print("\nPipeline verification completed successfully.")

print("\nCreated datasets:")
print("Training dataset:", train_dataset)
print("Validation dataset:", validation_dataset)
print("Testing dataset:", test_dataset)

print("\nSaved class weights:")
print(OUTPUT_DIR / "class_weights.json")

print("\nNote: This script verifies the pipeline; it does not train a model.")
