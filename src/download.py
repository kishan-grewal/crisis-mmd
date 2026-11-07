import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image

from data import DATA_DIR, ROW_COUNTS, TSV_DIR, read_tsv

EXCLUSIONS_PATH = DATA_DIR / "excluded_images.csv"
TSV_COMMIT = "8862149a36f485f980cfd6ac719cba65e296647c"
TSV_URL = f"https://raw.githubusercontent.com/firojalam/multimodal_social_media/{TSV_COMMIT}/data/task_data"
IMAGE_REPO = "QCRI/CrisisMMD"
IMAGE_COMMIT = "10a5626ba112ab9c50369c473a2062bcf205d708"


def fetch_tsv(name: str) -> None:
    path = TSV_DIR / name
    if not path.exists():
        urllib.request.urlretrieve(f"{TSV_URL}/{name}", path)
        print(f"downloaded {name}")


def image_problem(path: Path) -> str:
    if not path.exists():
        return "missing"
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError, ValueError):
        return "invalid"
    return ""


def main() -> None:
    TSV_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for task, splits in ROW_COUNTS.items():
        for split in splits:
            fetch_tsv(f"task_{task}_text_img_agreed_lab_{split}.tsv")
            frames.append(read_tsv(task, split))

    snapshot_download(
        IMAGE_REPO,
        repo_type="dataset",
        revision=IMAGE_COMMIT,
        allow_patterns="data_image/*",
        local_dir=DATA_DIR,
    )

    images = pd.concat(frames)[["image_id", "image"]].drop_duplicates("image_id")
    images["reason"] = [image_problem(DATA_DIR / path) for path in images["image"]]
    excluded = images[images["reason"] != ""]
    excluded.to_csv(EXCLUSIONS_PATH, index=False, encoding="utf-8")
    print(f"checked {len(images)} images, excluded {len(excluded)}")
    print(f"wrote {EXCLUSIONS_PATH}")


if __name__ == "__main__":
    main()
