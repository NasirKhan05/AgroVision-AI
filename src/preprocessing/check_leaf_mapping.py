from pathlib import PurePosixPath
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

tomato_paths = [
    item["text"]
    for split in ["train", "test"]
    for item in dataset[split]
    if item["text"].startswith("raw/color/Tomato___")
]

keys = set(leaf_map.keys())

print("=" * 65)
print("LEAF METADATA MATCHING INSPECTION")
print("=" * 65)

print("\nSample tomato image filenames:")
for path in tomato_paths[:10]:
    print(PurePosixPath(path).name)

print("\nSample metadata keys:")
for key in list(keys)[:15]:
    print(repr(key))

exact_matches = 0
stem_matches = 0
substring_matches = 0

for path in tomato_paths:
    filename = PurePosixPath(path).name
    stem = PurePosixPath(path).stem

    if filename in keys:
        exact_matches += 1

    if stem in keys:
        stem_matches += 1

    if any(key in filename for key in keys):
        substring_matches += 1

print("\nMatching results:")
print("Exact filename matches:", exact_matches)
print("Exact filename stem matches:", stem_matches)
print("Metadata key contained in filename:", substring_matches)

print("\nMetadata value examples for tomato classes:")
shown = 0

for key, values in leaf_map.items():
    if any(str(value).startswith("Tomato___") for value in values):
        print(repr(key), "=>", values)
        shown += 1
        if shown == 10:
            break

print("\nInspection completed. No files were modified.")
