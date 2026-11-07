import argparse
from datetime import datetime

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import CACHE_PATH, DATA_DIR, SPLITS, load_split
from energy import log_run, start_tracker

BATCH_SIZE = 64
DEBUG_IMAGES = 256


def extract(images: pd.DataFrame, device: str) -> torch.Tensor:
    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval().to(device)
    paths = images["image"].tolist()
    batches = []
    with torch.no_grad():
        for start in range(0, len(paths), BATCH_SIZE):
            pixels = []
            for path in paths[start : start + BATCH_SIZE]:
                with Image.open(DATA_DIR / path) as image:
                    pixels.append(preprocess(image.convert("RGB")))
            batches.append(model(torch.stack(pixels).to(device)).cpu())
    return torch.cat(batches)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if CACHE_PATH.exists() and not args.debug:
        print(f"{CACHE_PATH} already exists")
        return

    images = pd.concat(load_split("informative", split) for split in SPLITS)
    if args.debug:
        images = images.head(DEBUG_IMAGES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"extracting {len(images)} images on {device}")

    tracker = start_tracker()
    features = extract(images, device)
    if not args.debug:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        torch.save({"image_ids": images["image_id"].tolist(), "features": features}, CACHE_PATH)
    log_run(
        tracker,
        {
            "run_id": f"features-{datetime.now():%Y%m%d-%H%M%S}",
            "part": "A/B/C",
            "task": "features",
            "stage": "development",
            "run_type": "debug" if args.debug else "final",
            "model": "resnet18",
            "examples": len(images),
            "batch_size": BATCH_SIZE,
            "device": device,
            "status": "completed",
        },
    )


if __name__ == "__main__":
    main()
