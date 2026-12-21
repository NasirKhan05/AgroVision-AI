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

def get_leaf_id(path):
    filename = PurePosixPath(path).name
    identifier = filename.replace("_final_masked", "")

    if "___" in identifier:
        identifier = identifier.split("___")[-1]

    identifier = identifier.split("copy")[0]

    for extension in [".jpg", ".JPG", ".png", ".PNG"]:
        identifier = identifier.replace(extension, "")

    identifier = identifier.strip()
    key = identifier.lower()

    if key in leaf_map:
        suggestions = leaf_map[key]

        if len(suggestions) == 1:
            return suggestions[0]

        class_name = PurePosixPath(path).parent.name

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion

    return f"fallback_{identifier}"

train = {}
test = {}

for split_name, destination in [
    ("train", train),
    ("test", test)
]:
    for item in dataset[split_name]:
        path = item["text"]

        if not path.startswith("raw/color/Tomato___"):
            continue

        leaf_id = get_leaf_id(path)

        if leaf_id.startswith("fallback_"):
            destination.setdefault(leaf_id, []).append(path)

overlap = set(train) & set(test)

print("=" * 65)
print("FALLBACK OVERLAP DETAILS")
print("=" * 65)

print("Overlapping fallback identifiers:", len(overlap))

for identifier in sorted(overlap):
    print("\nIdentifier:", identifier)

    print("Training files:")
    for path in train[identifier]:
        print(" ", path)

    print("Testing files:")
    for path in test[identifier]:
        print(" ", path)

print("\nInspection completed. No files were modified.")
