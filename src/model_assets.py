from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "mrKhan7/agrovision-ai-assets"


def get_asset_path(filename: str, local_path: Path) -> Path:
    """Use a local asset if available; otherwise download it from Hugging Face."""

    if local_path.is_file():
        return local_path

    try:
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="model",
            local_dir=str(local_path.parent),
        )
        return Path(downloaded_path)

    except Exception as exc:
        raise RuntimeError(
            f"Could not download '{filename}' from Hugging Face "
            f"repository '{REPO_ID}'. Check the repository and filename. "
            f"Details: {exc}"
        ) from exc
