
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best_mobilenetv2_finetuned.keras"
MAPPING_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "plantvillage" / "class_mapping.json"
)
TEST_DIR = Path(r"C:\AgroVisionData\PlantVillage\test")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("Loading AgroVision AI model once...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(MAPPING_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

index_to_class = {
    index: name.replace("Tomato___", "").replace("_", " ")
    for name, index in class_mapping.items()
}

results = []

for class_dir in sorted(TEST_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    image_path = next(
        (
            path for path in sorted(class_dir.iterdir())
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        None
    )

    if image_path is None:
        continue

    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((128, 128))
        image_array = np.asarray(image, dtype=np.float32) / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = index_to_class[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    actual_class = class_dir.name.replace("Tomato___", "")
    actual_class = actual_class.replace("_", " ")

    # Normalize labels for comparison.
    actual_normalized = " ".join(actual_class.lower().split())
    predicted_normalized = " ".join(predicted_class.lower().split())

    correct = actual_normalized == predicted_normalized

    results.append({
        "Actual Class": actual_class,
        "Predicted Class": predicted_class,
        "Confidence (%)": round(confidence, 2),
        "Correct": correct,
        "Image": image_path.name
    })

df = pd.DataFrame(results)

print("\nAGROVISION AI - BATCH INFERENCE RESULTS")
print("=" * 90)
print(df.to_string(index=False))

if not df.empty:
    accuracy = df["Correct"].mean() * 100

    print("\nSUMMARY")
    print("=" * 50)
    print(f"Images tested: {len(df)}")
    print(f"Correct predictions: {df['Correct'].sum()}")
    print(f"Incorrect predictions: {(~df['Correct']).sum()}")
    print(f"Sample accuracy: {accuracy:.2f}%")

    output_path = (
        PROJECT_ROOT / "reports" / "dl_evaluation" /
        "inference_batch_results.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")
else:
    print("No images found.")
