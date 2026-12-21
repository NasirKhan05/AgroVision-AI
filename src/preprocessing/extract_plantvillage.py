from pathlib import Path, PurePosixPath
from collections import Counter
from huggingface_hub import hf_hub_download
from datasets import load_dataset
import zipfile
import shutil

# Dataset locations
CACHE_DIR = r"C:\AgroVisionData\hf_cache"
OUTPUT_DIR = Path(r"C:\AgroVisionData\PlantVillage")

# Download location (already cached)
archive_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="data.zip",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

# Load official training and testing manifests
dataset = load_dataset("mohanty/PlantVillage")

splits = {
    "train": dataset["train"],
    "test": dataset["test"]
}

# Select only tomato color images
selected = {}

for split_name, split_data in splits.items():
    selected[split_name] = [
        item["text"]
        for item in split_data
        if item["text"].startswith("raw/color/Tomato___")
        and item["text"].lower().endswith((".jpg", ".jpeg", ".png"))
    ]

print("Selected images:")
for split_name, paths in selected.items():
    print(f"{split_name}: {len(paths):,}")

# Extract only selected files
counts = Counter()

with zipfile.ZipFile(archive_path, "r") as archive:
    archive_names = set(archive.namelist())

    for split_name, paths in selected.items():
        for index, relative_path in enumerate(paths, start=1):
            if relative_path not in archive_names:
                raise FileNotFoundError(
                    f"Image missing from archive: {relative_path}"
                )

            parts = PurePosixPath(relative_path).parts

            if len(parts) != 4 or parts[0:2] != ("raw", "color"):
                raise ValueError(f"Unexpected image path: {relative_path}")

            class_name = parts[2]
            filename = parts[3]

            # Destination uses class folders and original filenames
            output_folder = OUTPUT_DIR / split_name / class_name
            output_folder.mkdir(parents=True, exist_ok=True)

            output_file = output_folder / filename

            # Copy only the selected image
            with archive.open(relative_path) as source:
                with output_file.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

            counts[split_name] += 1

            if index % 1000 == 0:
                print(f"{split_name}: extracted {index:,} images")

print("\nExtraction completed!")

for split_name in ("train", "test"):
    print(f"{split_name}: {counts[split_name]:,} images")

print(f"\nDataset location: {OUTPUT_DIR}")
