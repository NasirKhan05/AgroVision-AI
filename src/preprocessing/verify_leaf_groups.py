from pathlib import PurePosixPath
from collections import defaultdict
from huggingface_hub import hf_hub_download
from datasets import load_dataset
import json

CACHE_DIR = r"C:\AgroVisionData\hf_cache"

# Download leaf metadata
map_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="leaf_grouping/leaf-map.json",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

with open(map_path, encoding="utf-8") as file:
    leaf_map = json.load(file)

# Load official dataset manifests
dataset = load_dataset("mohanty/PlantVillage")

def get_leaf_id(image_path, class_name):
    filename = PurePosixPath(image_path).name

    image_identifier = filename.replace("_final_masked", "")

    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]

    image_identifier = image_identifier.split("copy")[0]

    for extension in [".jpg", ".JPG", ".png", ".PNG"]:
        image_identifier = image_identifier.replace(extension, "")

    image_identifier = image_identifier.strip()
    lookup_key = image_identifier.lower().strip()

    if lookup_key in leaf_map:
        suggestions = leaf_map[lookup_key]

        if len(suggestions) == 1:
            return suggestions[0]

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion

        return f"fallback_{image_identifier}"

    return f"fallback_{image_identifier}"


train_groups = defaultdict(set)
test_groups = defaultdict(set)

unknown_train = 0
unknown_test = 0
total_train = 0
total_test = 0

for item in dataset["train"]:
    path = item["text"]

    if not path.startswith("raw/color/Tomato___"):
        continue

    class_name = PurePosixPath(path).parent.name
    leaf_id = get_leaf_id(path, class_name)

    train_groups[leaf_id].add(class_name)
    total_train += 1

    if leaf_id.startswith("fallback_"):
        unknown_train += 1

for item in dataset["test"]:
    path = item["text"]

    if not path.startswith("raw/color/Tomato___"):
        continue

    class_name = PurePosixPath(path).parent.name
    leaf_id = get_leaf_id(path, class_name)

    test_groups[leaf_id].add(class_name)
    total_test += 1

    if leaf_id.startswith("fallback_"):
        unknown_test += 1

# Find groups appearing in both splits
overlap = set(train_groups) & set(test_groups)

print("=" * 65)
print("PLANTVILLAGE LEAF GROUP VERIFICATION")
print("=" * 65)

print(f"\nTomato training images: {total_train}")
print(f"Tomato testing images:  {total_test}")

print(f"\nUnique training leaf groups: {len(train_groups)}")
print(f"Unique testing leaf groups:  {len(test_groups)}")

print(f"\nUnknown/fallback training IDs: {unknown_train}")
print(f"Unknown/fallback testing IDs:  {unknown_test}")

print(f"\nLeaf groups appearing in BOTH splits: {len(overlap)}")

if overlap:
    print("\nExamples of overlapping groups:")
    for group in list(overlap)[:10]:
        print(group)
else:
    print("\nNo overlapping leaf groups found.")

print("\nSample matched training groups:")
shown = 0

for group in train_groups:
    if not group.startswith("fallback_"):
        print(group)
        shown += 1

        if shown == 10:
            break

print("\nVerification completed. No files were modified.")
