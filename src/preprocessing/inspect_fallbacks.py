from pathlib import PurePosixPath
from collections import Counter
from huggingface_hub import hf_hub_download
from datasets import load_dataset
import json

CACHE_DIR = r"C:\AgroVisionData\hf_cache"

map_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="leaf_grouping/leaf-map.json",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

with open(map_path, encoding="utf-8") as file:
    leaf_map = json.load(file)

dataset = load_dataset("mohanty/PlantVillage")

def get_identifier(path):
    filename = PurePosixPath(path).name
    identifier = filename.replace("_final_masked", "")

    if "___" in identifier:
        identifier = identifier.split("___")[-1]

    identifier = identifier.split("copy")[0]

    for extension in [".jpg", ".JPG", ".png", ".PNG"]:
        identifier = identifier.replace(extension, "")

    return identifier.strip()

fallback_examples = []
matched_count = 0
total_count = 0

for split in ["train", "test"]:
    for item in dataset[split]:
        path = item["text"]

        if not path.startswith("raw/color/Tomato___"):
            continue

        total_count += 1
        identifier = get_identifier(path)
        key = identifier.lower().strip()

        if key in leaf_map:
            matched_count += 1
        elif len(fallback_examples) < 25:
            fallback_examples.append({
                "split": split,
                "class": PurePosixPath(path).parent.name,
                "filename": PurePosixPath(path).name,
                "identifier": identifier,
                "lookup_key": key
            })

print("=" * 65)
print("FALLBACK IDENTIFIER INVESTIGATION")
print("=" * 65)

print(f"\nTotal tomato images: {total_count}")
print(f"Direct metadata key matches: {matched_count}")
print(f"Unmatched images: {total_count - matched_count}")

print("\nExamples of unmatched images:")

for example in fallback_examples:
    print("\nSplit:", example["split"])
    print("Class:", example["class"])
    print("Filename:", example["filename"])
    print("Extracted identifier:", example["identifier"])
    print("Lookup key:", example["lookup_key"])

print("\nInvestigation completed. No files were modified.")
