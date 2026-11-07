# crisis-mmd

Multimodal (tweet text + image) disaster-information classification on CrisisMMD v2.0.

## Setup

Requires **Python 3.12 or 3.13**; check with `python --version`. Everything installs from PyPI: Windows and macOS get CPU-only torch, Linux gets the CUDA build (it also runs fine on CPU-only machines). The code uses a GPU when one is available.

### pip (default)

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv  # or: py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned  # one-time, if activation is blocked
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3.13 -m venv .venv  # or: python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### uv (alternative)

If you don't have uv yet, install it ([docs](https://docs.astral.sh/uv/getting-started/installation/)), then open a new terminal:

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from the repo root:

```bash
uv sync
```

This creates `.venv` with Python 3.13 (downloaded if needed) and installs the exact versions in `uv.lock`, including dev tools (`ipykernel`, `ruff`). To use Python 3.12 instead, run `uv sync --python 3.12`. Run commands with `uv run <cmd>` or activate `.venv` as above.

### Check the install

```bash
python -c "import sys, torch, torchvision; print(sys.version.split()[0], torch.__version__, torchvision.__version__)"
```

Expected: `3.13.x 2.15.0+cpu 0.29.2+cpu` on Windows, `3.13.x 2.15.0+cu<version> 0.29.2+cu<version>` on Linux (or `3.12.x ...`). On a Linux GPU machine, `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

## Data

```bash
python src/download.py
```

This fetches about 2 GB into `data/`, checks row counts against the expected totals, and writes any missing or unreadable images to `data/excluded_images.csv`. Rerunning resumes an interrupted download.

The original `crisisnlp.qcri.org` links did not resolve on 2026-11-07, so these sources are used, both pinned to a commit in `download.py`:

- Agreed-label splits: `data/task_data/` in [firojalam/multimodal_social_media](https://github.com/firojalam/multimodal_social_media), the authors' repo.
- Images: `data_image/` in [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) on Hugging Face, licensed CC BY-NC-SA 4.0.

## Features

```bash
python src/features.py
```

This caches 512-dimensional frozen ResNet18 features to `cache/resnet18_features.pt`, keyed by `image_id`. It stops straight away if the cache already exists.

## Training

Run one model, for example fusion with a BiLSTM on Part A:

```bash
python src/train.py --part A --inputs fusion --encoder bilstm --lr 0.0003 --seed 0
```

Add `--debug` for a quick end-to-end check on a tiny subset. Each run writes to `runs/<run_id>/` and adds a row to `runs/runs.csv`. Test data is only used with `--run-type final`.

Run every experiment, then build the tables and figures:

```bash
python src/sweep.py
python src/report.py
python src/report_env.py
```

`sweep.py` picks the learning rate, the text encoder and the modality dropout rate on validation data, then runs Parts A, B and C with seeds 0, 1 and 2. It skips finished runs, so rerunning it is safe.

### CPU

The commands are the same. The code uses a GPU if there is one and the CPU otherwise. To force the CPU on a Linux GPU machine, put `CUDA_VISIBLE_DEVICES=` in front of a command. Feature extraction is the slow step without a GPU, so copy `cache/resnet18_features.pt` from another machine to skip it.

## Results

Final outputs are in `results/`: tables as CSV, `figures/`, per-example `predictions/`, the run log `runs.csv`, and a selected checkpoint per compulsory task in `checkpoints/`.

Hardware: AMD Ryzen 7 7800X3D, NVIDIA RTX 4090, 62 GB RAM, Ubuntu 24.04. Settings: Adam, batch size 64, at most 20 epochs, early-stopping patience 3, learning rate 0.0003, modality dropout 0.15.

## Licences

CrisisMMD images are CC BY-NC-SA 4.0 and are not included here. ResNet18 weights come from torchvision.

## Updating dependencies

Dependencies are managed with uv; `requirements.txt` is generated from `uv.lock`, so never edit it by hand.

```bash
uv add <package>  # or uv remove <package>
uv export --no-hashes --no-emit-project -o requirements.txt
```
