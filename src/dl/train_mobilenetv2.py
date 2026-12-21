
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_DIR = Path("data/processed/plantvillage")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/dl_evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("=" * 65)
print("AGROVISION AI - MOBILENETV2 TRANSFER LEARNING")
print("=" * 65)


# =====================================================
# 2. LOAD CLASS MAPPING AND MANIFESTS
# =====================================================

with open(
    DATA_DIR / "class_mapping.json",
    encoding="utf-8"
) as file:
    class_mapping = json.load(file)

class_names = list(class_mapping.keys())
NUM_CLASSES = len(class_names)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

print("\nClasses:", NUM_CLASSES)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))

train_paths = train_df["image_path"].astype(str).to_numpy()
val_paths = val_df["image_path"].astype(str).to_numpy()

train_labels = (
    train_df["label"].map(class_mapping).to_numpy(dtype=np.int32)
)

val_labels = (
    val_df["label"].map(class_mapping).to_numpy(dtype=np.int32)
)

if pd.isna(train_labels).any() or pd.isna(val_labels).any():
    raise ValueError("Some labels are missing from class_mapping.json")


# =====================================================
# 3. LOAD CLASS WEIGHTS
# =====================================================


with open(
    REPORT_DIR / "class_weights.json",
    encoding="utf-8"
) as file:
    saved_weights = json.load(file)

class_weights = {}

for key, weight in saved_weights.items():

    # Handle class-name keys.
    if key in class_mapping:
        class_index = int(class_mapping[key])

    # Handle numeric class-index keys.
    else:
        class_index = int(key)

    class_weights[class_index] = float(weight)

# Verify all 10 classes have weights.
if set(class_weights.keys()) != set(range(NUM_CLASSES)):
    raise ValueError(
        f"Invalid class weights. Expected indexes 0 to "
        f"{NUM_CLASSES - 1}, got {sorted(class_weights.keys())}"
    )

print("\nClass weights loaded successfully.")
print(class_weights)


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def load_image(image_path, label):

    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    # Keep pixel values between 0 and 1.
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=2000,
            seed=SEED
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset


train_dataset = create_dataset(
    train_paths,
    train_labels,
    training=True
)

val_dataset = create_dataset(
    val_paths,
    val_labels
)

print("\nTensorFlow datasets created successfully.")


# =====================================================
# 5. LOAD PRETRAINED MOBILENETV2
# =====================================================

print("\nLoading pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained feature extraction layers.
base_model.trainable = False

print("MobileNetV2 loaded successfully.")
print("Pretrained layers frozen.")


# =====================================================
# 6. BUILD CLASSIFICATION MODEL
# =====================================================

inputs = tf.keras.Input(
    shape=(128, 128, 3),
    name="input_image"
)

# Data augmentation.
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.08)(x)
x = tf.keras.layers.RandomZoom(0.10)(x)

# Convert [0, 1] images to [-1, 1],
# which is the expected MobileNetV2 input range.
x = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(x)

# Extract pretrained image features.
x = base_model(
    x,
    training=False
)

# Classification head.
x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.30)(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="predictions"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="AgroVision_MobileNetV2"
)

model.summary()


# =====================================================
# 7. COMPILE MODEL
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# =====================================================
# 8. TRAINING CALLBACKS
# =====================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_DIR / "best_mobilenetv2.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        REPORT_DIR / "mobilenetv2_training_history.csv"
    )
]


# =====================================================
# 9. TRAIN MODEL
# =====================================================

print("\nStarting MobileNetV2 training...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# =====================================================
# 10. SAVE FINAL MODEL
# =====================================================

model.save(
    MODEL_DIR / "final_mobilenetv2.keras"
)

print("\nFinal model saved successfully.")


# =====================================================
# 11. SAVE TRAINING METRICS
# =====================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    REPORT_DIR / "mobilenetv2_training_metrics.csv",
    index=False
)

best_epoch = int(
    np.argmin(history.history["val_loss"]) + 1
)

best_val_loss = float(
    np.min(history.history["val_loss"])
)

best_val_accuracy = float(
    np.max(history.history["val_accuracy"])
)

print("\n" + "=" * 65)
print("MOBILENETV2 TRAINING SUMMARY")
print("=" * 65)

print("Best epoch:", best_epoch)
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best validation accuracy: {best_val_accuracy:.4%}")


# =====================================================
# 12. PLOT TRAINING ACCURACY
# =====================================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("MobileNetV2 Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "mobilenetv2_accuracy.png",
    dpi=300
)

plt.close()


# =====================================================
# 13. PLOT TRAINING LOSS
# =====================================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("MobileNetV2 Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "mobilenetv2_loss.png",
    dpi=300
)

plt.close()


# =====================================================
# 14. FINAL MESSAGE
# =====================================================

print("\nGenerated files:")

for filename in [
    "best_mobilenetv2.keras",
    "final_mobilenetv2.keras"
]:
    print(MODEL_DIR / filename)

for filename in [
    "mobilenetv2_training_history.csv",
    "mobilenetv2_training_metrics.csv",
    "mobilenetv2_accuracy.png",
    "mobilenetv2_loss.png"
]:
    print(REPORT_DIR / filename)

print("\nMobileNetV2 training completed.")
