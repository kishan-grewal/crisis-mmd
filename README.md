# crisis-mmd

Multimodal (tweet text + image) disaster-information classification on CrisisMMD v2.0.

## Setup

Requires **Python 3.12 or 3.13**; check with `python --version`. The environment is CPU-only on every OS.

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

`requirements.txt` includes CPU-only torch and torchvision, fetched from the PyTorch CPU index via the `--extra-index-url` line at the top of the file. **Linux users:** don't run a plain `pip install torch` separately; from PyPI that downloads the multi-GB CUDA build instead.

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

Expected: `3.13.x 2.15.0+cpu 0.29.2+cpu` (or `3.12.x ...`).

## Updating dependencies

Dependencies are managed with uv; `requirements.txt` is generated from `uv.lock`, so never edit it by hand.

```bash
uv add <package>  # or uv remove <package>
uv export --no-hashes --no-emit-project --emit-index-url -o requirements.txt
```

`--emit-index-url` writes the PyTorch CPU index line into `requirements.txt`; without it, pip can't find the `+cpu` torch wheels.
