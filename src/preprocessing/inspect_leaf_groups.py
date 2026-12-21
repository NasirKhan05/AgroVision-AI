from huggingface_hub import hf_hub_download
import json

CACHE_DIR = r"C:\AgroVisionData\hf_cache"

# Download metadata files (small files, not the image archive)
readme_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="README.md",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

map_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="leaf_grouping/leaf-map.json",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

print("=" * 60)
print("DATASET README")
print("=" * 60)

with open(readme_path, encoding="utf-8") as file:
    for line in file.readlines()[:80]:
        print(line, end="")

print("\n" + "=" * 60)
print("LEAF GROUP MAP STRUCTURE")
print("=" * 60)

with open(map_path, encoding="utf-8") as file:
    data = json.load(file)

print("Data type:", type(data).__name__)

if isinstance(data, dict):
    print("Number of top-level entries:", len(data))
    for key, value in list(data.items())[:5]:
        print(repr(key), ":", repr(value)[:300])

elif isinstance(data, list):
    print("Number of entries:", len(data))
    for item in data[:5]:
        print(repr(item)[:300])

print("\nMetadata inspection completed.")
