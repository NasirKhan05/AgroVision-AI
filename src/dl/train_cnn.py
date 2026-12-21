from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight


# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed/plantvillage")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/dl_evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("=" * 65)
print("AGROVISION AI - CUSTOM CNN TRAINING")
print("=" * 65)


# ==================================================
# 2. LOAD DATA
# ==================================================

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_names = list(class_mapping.keys())
num_classes = len(class_names)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

train_paths = train_df["image_path"].astype(str).to_numpy()
val_paths = val_df["image_path"].astype(str).to_numpy()

train_labels = train_df["label"].map(class_mapping).to_numpy(dtype=np.int32)
val_labels = val_df["label"].map(class_mapping).to_numpy(dtype=np.int32)

print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Number of classes:", num_classes)


# ==================================================
# 3. IMAGE PREPROCESSING
# ==================================================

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


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            min(len(paths), 2048),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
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


# ==================================================
# 4. CLASS WEIGHTS
# ==================================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=train_labels
)

class_weights = {
    int(index): float(weight)
    for index, weight in enumerate(weights)
}


# ==================================================
# 5. DATA AUGMENTATION
# ==================================================

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
    ],
    name="data_augmentation"
)


# ==================================================
# 6. BUILD CNN ARCHITECTURE
# ==================================================

inputs = tf.keras.Input(
    shape=(128, 128, 3),
    name="leaf_image"
)

x = augmentation(inputs)

# Convolution Block 1
x = tf.keras.layers.Conv2D(
    32,
    (3, 3),
    padding="same",
    use_bias=False
)(x)

x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = tf.keras.layers.MaxPooling2D((2, 2))(x)

# Convolution Block 2
x = tf.keras.layers.Conv2D(
    64,
    (3, 3),
    padding="same",
    use_bias=False
)(x)

x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = tf.keras.layers.MaxPooling2D((2, 2))(x)

# Convolution Block 3
x = tf.keras.layers.Conv2D(
    128,
    (3, 3),
    padding="same",
    use_bias=False
)(x)

x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = tf.keras.layers.MaxPooling2D((2, 2))(x)

# Feature aggregation
x = tf.keras.layers.GlobalAveragePooling2D()(x)

# Classification head
x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    name="disease_predictions"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="AgroVision_Custom_CNN"
)


# ==================================================
# 7. COMPILE MODEL
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN Architecture:")
model.summary()


# ==================================================
# 8. TRAINING CALLBACKS
# ==================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_cnn.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        str(REPORT_DIR / "cnn_training_history.csv")
    )
]


# ==================================================
# 9. TRAIN MODEL
# ==================================================

print("\nStarting CNN training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)


# ==================================================
# 10. SAVE FINAL MODEL
# ==================================================

model.save(MODEL_DIR / "final_cnn.keras")

print("\nModel saved successfully.")


# ==================================================
# 11. SAVE TRAINING HISTORY
# ==================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    REPORT_DIR / "cnn_training_metrics.csv",
    index=False
)


# ==================================================
# 12. PLOT ACCURACY
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    REPORT_DIR / "cnn_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 13. PLOT LOSS
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    REPORT_DIR / "cnn_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 14. FINAL SUMMARY
# ==================================================

best_epoch = int(
    np.argmin(history.history["val_loss"]) + 1
)

best_val_accuracy = max(history.history["val_accuracy"])

print("\n" + "=" * 65)
print("CNN TRAINING COMPLETED")
print("=" * 65)

print("Best validation loss epoch:", best_epoch)
print(f"Best validation accuracy: {best_val_accuracy:.4f}")

print("\nGenerated files:")
print(MODEL_DIR / "best_cnn.keras")
print(MODEL_DIR / "final_cnn.keras")
print(REPORT_DIR / "cnn_training_history.csv")
print(REPORT_DIR / "cnn_training_metrics.csv")
print(REPORT_DIR / "cnn_accuracy.png")
print(REPORT_DIR / "cnn_loss.png")

print("\nThe official test dataset has not been used.")
