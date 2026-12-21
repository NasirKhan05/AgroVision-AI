from pathlib import Path
import pandas as pd
import json

from sklearn.model_selection import train_test_split

# Dataset locations
DATASET_DIR = Path(r"C:\AgroVisionData\PlantVillage")

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

# Output directory inside the project
OUTPUT_DIR = Path("data/processed/plantvillage")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def collect_images(directory):
    records = []

    for class_dir in sorted(directory.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name

        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "image_path": str(image_path.resolve()),
                    "label": class_name
                })

    return pd.DataFrame(records)


print("=" * 65)
print("AGROVISION AI - DATASET SPLITTING")
print("=" * 65)

# Collect official training and testing images
train_df = collect_images(TRAIN_DIR)
test_df = collect_images(TEST_DIR)

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing images were not found. Check dataset paths.")

# Confirm that both splits contain the same classes
train_classes = set(train_df["label"].unique())
test_classes = set(test_df["label"].unique())

if train_classes != test_classes:
    raise ValueError(
        f"Class mismatch!\nTraining: {train_classes}\nTesting: {test_classes}"
    )

# Create reproducible stratified validation split
train_split, val_split = train_test_split(
    train_df,
    test_size=0.15,
    random_state=42,
    stratify=train_df["label"]
)

# Reset indexes
train_split = train_split.reset_index(drop=True)
val_split = val_split.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Save CSV manifests
train_split.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_split.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Save class names and their numeric IDs
class_names = sorted(train_classes)

class_mapping = {
    class_name: index
    for index, class_name in enumerate(class_names)
}

with open(OUTPUT_DIR / "class_mapping.json", "w", encoding="utf-8") as file:
    json.dump(class_mapping, file, indent=4)

# Display summary
print("\nDataset split completed successfully!")
print(f"\nTraining images:   {len(train_split):,}")
print(f"Validation images: {len(val_split):,}")
print(f"Testing images:    {len(test_df):,}")
print(f"Total images:      {len(train_split) + len(val_split) + len(test_df):,}")

print("\nClass distribution:")
summary = pd.DataFrame({
    "Training": train_split["label"].value_counts(),
    "Validation": val_split["label"].value_counts(),
    "Testing": test_df["label"].value_counts()
}).fillna(0).astype(int)

print(summary.to_string())

print("\nSaved files:")
for file_path in sorted(OUTPUT_DIR.iterdir()):
    print(" ", file_path)

print("\nAll done. Original image files were not modified.")
