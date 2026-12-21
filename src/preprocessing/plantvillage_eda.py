from pathlib import Path
from collections import Counter
import random

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Dataset and report locations
DATA_DIR = Path(r"C:\AgroVisionData\PlantVillage")
REPORT_DIR = Path("reports/dl_evaluation")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
random.seed(42)

records = []
samples = {}
corrupted = []
dimensions = Counter()

print("=" * 60)
print("AGROVISION AI - PLANTVILLAGE IMAGE EDA")
print("=" * 60)

# Inspect training and testing images
for split in ["train", "test"]:
    split_dir = DATA_DIR / split

    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        records.append({
            "Split": split,
            "Class": class_dir.name.replace("Tomato___", ""),
            "Images": len(images)
        })

        if split == "train" and images:
            samples[class_dir.name] = random.choice(images)

        # Verify images and collect dimensions
        for image_path in images:
            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    dimensions[img.size] += 1

            except Exception as error:
                corrupted.append((str(image_path), str(error)))

# Create results DataFrame
df = pd.DataFrame(records)

print("\n1. IMAGE COUNTS")
print(df.to_string(index=False))

print("\n2. TOTAL IMAGES")
print(f"Training: {df[df['Split'] == 'train']['Images'].sum():,}")
print(f"Testing:  {df[df['Split'] == 'test']['Images'].sum():,}")

print("\n3. NUMBER OF CLASSES")
print(df["Class"].nunique())

print("\n4. IMAGE DIMENSIONS (Top 10)")
for size, count in dimensions.most_common(10):
    print(f"{size}: {count:,} images")

print("\n5. CORRUPTED IMAGES")
print(f"Total: {len(corrupted)}")

if corrupted:
    for path, error in corrupted[:10]:
        print(path, error)

# Save class distribution
sns.set_theme(style="whitegrid")

plt.figure(figsize=(15, 7))
sns.barplot(data=df, x="Class", y="Images", hue="Split")
plt.title("PlantVillage Tomato Class Distribution")
plt.xlabel("Disease Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(REPORT_DIR / "plantvillage_class_distribution.png", dpi=150)
plt.close()

# Save sample image grid
fig, axes = plt.subplots(2, 5, figsize=(16, 8))
axes = axes.flatten()

for ax, (class_name, image_path) in zip(axes, sorted(samples.items())):
    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(class_name.replace("Tomato___", "").replace("_", " "),
                 fontsize=9)
    ax.axis("off")

plt.suptitle("PlantVillage - One Training Sample per Class", fontsize=15)
plt.tight_layout()
plt.savefig(REPORT_DIR / "plantvillage_sample_images.png", dpi=150)
plt.close()

# Save image counts
df.to_csv(REPORT_DIR / "plantvillage_class_counts.csv", index=False)

print("\nEDA completed successfully!")
print(f"Reports saved in: {REPORT_DIR.resolve()}")
