import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

DATA_DIR = Path("data")
TSV_DIR = DATA_DIR / "task_data"
CACHE_PATH = Path("cache/resnet18_features.pt")
RUNS_CSV = Path("runs/runs.csv")
SPLITS = ["train", "dev", "test"]
NUM_IMAGES = 12708
FEATURE_DIM = 512
BATCH_SIZE = 64
DEBUG_IMAGES = 256


def load_images() -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        frames.append(
            pd.read_csv(
                TSV_DIR / f"task_informative_text_img_agreed_lab_{split}.tsv",
                sep="\t",
                dtype=str,
                quoting=csv.QUOTE_NONE,
                encoding="utf-8",
                keep_default_na=False,
            )
        )
    images = pd.concat(frames)[["image_id", "image"]]
    assert len(images) == NUM_IMAGES and images["image_id"].is_unique
    excluded = pd.read_csv(DATA_DIR / "excluded_images.csv", dtype=str, encoding="utf-8")
    return images[~images["image_id"].isin(excluded["image_id"])]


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
            if start % (BATCH_SIZE * 40) == 0:
                print(f"features {start} of {len(paths)}")
    return torch.cat(batches)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if CACHE_PATH.exists() and not args.debug:
        print(f"{CACHE_PATH} already exists")
        return

    images = load_images()
    if args.debug:
        images = images.head(DEBUG_IMAGES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_id = f"features-{datetime.now():%Y%m%d-%H%M%S}"
    RUNS_CSV.parent.mkdir(exist_ok=True)
    CACHE_PATH.parent.mkdir(exist_ok=True)
    print(f"run {run_id} images {len(images)} device {device}")

    tracker = OfflineEmissionsTracker(
        country_iso_code="GBR",
        measure_power_secs=1,
        save_to_file=False,
        log_level="error",
        tracking_mode="machine",
        force_mode_cpu_load=True,
    )
    status = "failed"
    start = time.perf_counter()
    tracker.start()
    try:
        features = extract(images, device)
        assert features.shape == (len(images), FEATURE_DIM)
        assert torch.isfinite(features).all()
        if not args.debug:
            torch.save({"image_ids": images["image_id"].tolist(), "features": features}, CACHE_PATH)
        status = "completed"
    finally:
        tracker.stop()
        emissions = tracker.final_emissions_data
        row = {
            "run_id": run_id,
            "part": "A/B/C",
            "task": "features",
            "stage": "development",
            "run_type": "debug" if args.debug else "final",
            "model": "resnet18",
            "seed": "",
            "examples": len(images),
            "fraction": len(images) / NUM_IMAGES,
            "epochs": "",
            "batch_size": BATCH_SIZE,
            "cpu": emissions.cpu_model,
            "gpu": emissions.gpu_model,
            "device": device,
            "ram_gb": emissions.ram_total_size,
            "runtime_s": time.perf_counter() - start,
            "energy_kwh": emissions.energy_consumed,
            "carbon_g_per_kwh": emissions.emissions / emissions.energy_consumed * 1000,
            "carbon_source": "codecarbon offline, GBR annual average",
            "emissions_kg": emissions.emissions,
            "val_macro_f1": "",
            "test_macro_f1": "",
            "status": status,
            "cache_used": False,
            "rerun_reason": "",
        }
        write_header = not RUNS_CSV.exists()
        pd.DataFrame([row]).to_csv(
            RUNS_CSV, mode="a", header=write_header, index=False, encoding="utf-8"
        )
    print(f"run {run_id} {status} {row['runtime_s']:.1f}s {row['energy_kwh']:.6f} kWh")


if __name__ == "__main__":
    main()
