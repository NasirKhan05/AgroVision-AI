
from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA_DIR = Path("data/processed/plantvillage")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/dl_evaluation")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42
UNFREEZE_FROM = 116
LEARNING_RATE = 1e-5

BASELINE_MODEL = MODEL_DIR / "best_mobilenetv2.keras"
BEST_MODEL = MODEL_DIR / "best_mobilenetv2_finetuned.keras"
FINAL_MODEL = MODEL_DIR / "final_mobilenetv2_finetuned.keras"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("=" * 65)
print("AGROVISION AI - MOBILENETV2 FINE-TUNING")
print("=" * 65)


# =====================================================
# 2. LOAD DATA
# =====================================================

with open(DATA_DIR / "class_mapping.json", encoding="utf-8") as f:
    class_mapping = json.load(f)

NUM_CLASSES = len(class_mapping)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

train_paths = train_df["image_path"].astype(str).to_numpy()
val_paths = val_df["image_path"].astype(str).to_numpy()

train_labels = train_df["label"].map(
    class_mapping
).to_numpy(dtype=np.int32)

val_labels = val_df["label"].map(
    class_mapping
).to_numpy(dtype=np.int32)

if pd.isna(train_labels).any() or pd.isna(val_labels).any():
    raise ValueError("Unknown labels found in dataset manifests.")

print("Classes:", NUM_CLASSES)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# =====================================================
# 3. LOAD CLASS WEIGHTS
# =====================================================

with open(REPORT_DIR / "class_weights.json", encoding="utf-8") as f:
    saved_weights = json.load(f)

class_weights = {}

for key, weight in saved_weights.items():
    if key in class_mapping:
        class_index = int(class_mapping[key])
    else:
        class_index = int(key)

    class_weights[class_index] = float(weight)

if set(class_weights) != set(range(NUM_CLASSES)):
    raise ValueError("Class weights do not match all class indexes.")

print("Class weights loaded successfully.")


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

print("Datasets prepared successfully.")


# =====================================================
# 5. LOAD EXISTING TRAINED MODEL
# =====================================================

if not BASELINE_MODEL.exists():
    raise FileNotFoundError(BASELINE_MODEL)

print("\nLoading existing best MobileNetV2 model...")

model = tf.keras.models.load_model(
    BASELINE_MODEL,
    compile=False
)

base_model = model.get_layer("mobilenetv2_1.00_128")


# =====================================================
# 6. UNFREEZE DEEPER LAYERS
# =====================================================

base_model.trainable = True

for index, layer in enumerate(base_model.layers):

    should_unfreeze = index >= UNFREEZE_FROM

    # Always keep BatchNormalization layers frozen.
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = should_unfreeze

trainable_layers = [
    layer.name
    for layer in base_model.layers
    if layer.trainable
]

print("\nFine-tuning configuration:")
print("Unfreeze starting index:", UNFREEZE_FROM)
print("Trainable backbone layers:", len(trainable_layers))
print("Trainable backbone layer names:", trainable_layers)

print(
    "Total trainable parameters:",
    sum(
        tf.keras.backend.count_params(w)
        for w in model.trainable_weights
    )
)


# =====================================================
# 7. COMPILE WITH LOW LEARNING RATE
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# =====================================================
# 8. CALLBACKS
# =====================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=BEST_MODEL,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=1,
        min_lr=1e-7,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        REPORT_DIR / "mobilenetv2_finetuning_history.csv"
    )
]


# =====================================================
# 9. FINE-TUNE
# =====================================================

print("\nStarting fine-tuning...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# =====================================================
# 10. LOAD AND SAVE BEST FINE-TUNED MODEL
# =====================================================

if not BEST_MODEL.exists():
    raise RuntimeError(
        "No fine-tuned checkpoint was saved. "
        "Check the training output."
    )

best_model = tf.keras.models.load_model(
    BEST_MODEL,
    compile=False
)

best_model.save(FINAL_MODEL)

print("\nBest fine-tuned model saved.")


# =====================================================
# 11. EVALUATE ON VALIDATION DATA ONLY
# =====================================================

val_loss, val_accuracy = best_model.evaluate(
    val_dataset,
    verbose=1
)

results = {
    "validation_loss": float(val_loss),
    "validation_accuracy": float(val_accuracy),
    "epochs_completed": len(history.history["loss"]),
    "learning_rate": LEARNING_RATE,
    "unfreeze_from_layer_index": UNFREEZE_FROM,
    "batch_normalization_frozen": True
}

with open(
    REPORT_DIR / "mobilenetv2_finetuning_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 65)
print("FINE-TUNING RESULTS")
print("=" * 65)

print("Epochs completed:", results["epochs_completed"])
print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {val_accuracy:.4%}")

print("\nSaved files:")
print(BEST_MODEL)
print(FINAL_MODEL)
print(REPORT_DIR / "mobilenetv2_finetuning_history.csv")
print(REPORT_DIR / "mobilenetv2_finetuning_metrics.json")

print("\nMobileNetV2 fine-tuning completed.")
