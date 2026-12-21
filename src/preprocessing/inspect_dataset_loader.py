from huggingface_hub import hf_hub_download

CACHE_DIR = r"C:\AgroVisionData\hf_cache"

script_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="plant_village.py",
    repo_type="dataset",
    cache_dir=CACHE_DIR
)

print("Dataset loader location:")
print(script_path)

print("\n" + "=" * 65)
print("DATASET LOADER CONTENT")
print("=" * 65)

with open(script_path, encoding="utf-8") as file:
    content = file.read()

print(content)
