import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import LABELS, ROW_COUNTS, build_vocab, load_features, load_split, to_tensors
from energy import log_run, start_tracker
from models import Model

RUNS_DIR = Path("runs")
BATCH_SIZE = 64
MAX_EPOCHS = 20
PATIENCE = 3
DEBUG_ROWS = 256
TASKS = {"A": "informative", "B": "humanitarian", "C": "informative"}
MASK_SEEDS = {"dev": 1234, "test": 5678}
COMPLETE = "complete"
CONDITIONS = {
    COMPLETE: (0.0, 0.0),
    "image_25": (0.25, 0.0),
    "image_50": (0.5, 0.0),
    "text_25": (0.0, 0.25),
    "text_50": (0.0, 0.5),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["A", "B", "C"], required=True)
    parser.add_argument("--inputs", choices=["majority", "text", "image", "fusion"], required=True)
    parser.add_argument("--encoder", choices=["textcnn", "bilstm"], default="textcnn")
    parser.add_argument("--loss", choices=["ce", "weighted"], default="ce")
    parser.add_argument("--modality-dropout", type=float, default=0.0)
    parser.add_argument("--no-indicators", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--run-type", choices=["debug", "exploratory", "final", "failed"], default="exploratory"
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.debug:
        args.run_type = "debug"
    return args


def model_name(args: argparse.Namespace) -> str:
    name = args.inputs
    if args.inputs in ["text", "fusion"]:
        name += f"-{args.encoder}"
    if args.loss == "weighted":
        name += "-weighted"
    if args.modality_dropout > 0:
        name += f"-md{args.modality_dropout}"
    if args.no_indicators:
        name += "-noind"
    return name


def make_run_id(args: argparse.Namespace) -> str:
    run_id = f"{args.part.lower()}-{model_name(args)}-lr{args.lr}-s{args.seed}-{args.run_type}"
    if args.debug:
        run_id += f"-{datetime.now():%H%M%S}"
    return run_id


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_masks(n: int, split: str) -> dict[str, torch.Tensor]:
    # same masks for every model: depends only on the split, never the run seed
    generator = torch.Generator().manual_seed(MASK_SEEDS[split])
    masks = {}
    for name, (image_missing, text_missing) in CONDITIONS.items():
        available = torch.ones(n, 2)
        for column, missing in enumerate([image_missing, text_missing]):
            order = torch.randperm(n, generator=generator)
            available[order[: round(n * missing)], column] = 0
        masks[name] = available
    return masks


def predict(
    model: Model, tensors: dict[str, torch.Tensor], available: torch.Tensor, device: str
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(
            tensors["tokens"].to(device),
            tensors["lengths"],
            tensors["image"].to(device),
            available.to(device),
        )
    return logits.softmax(dim=1).cpu().numpy()


def macro_f1(labels: torch.Tensor, probs: np.ndarray) -> float:
    classes = list(range(probs.shape[1]))
    return f1_score(labels, probs.argmax(axis=1), labels=classes, average="macro", zero_division=0)


def score(
    model: Model,
    tensors: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    device: str,
) -> dict[str, np.ndarray]:
    return {name: predict(model, tensors, mask, device) for name, mask in masks.items()}


def train_one_epoch(
    model: Model,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    loss_fn: nn.Module,
    modality_dropout: float,
    device: str,
) -> float:
    model.train()
    total = 0.0
    for tokens, lengths, image, label in loader:
        available = torch.ones(len(label), 2)
        if modality_dropout > 0:
            draw = torch.rand(len(label))
            available[draw < modality_dropout, 0] = 0
            available[(draw >= modality_dropout) & (draw < 2 * modality_dropout), 1] = 0
        optimiser.zero_grad()
        logits = model(tokens.to(device), lengths, image.to(device), available.to(device))
        loss = loss_fn(logits, label.to(device))
        loss.backward()
        optimiser.step()
        total += loss.item() * len(label)
    return total / len(loader.dataset)


def fit(
    model: Model,
    args: argparse.Namespace,
    train: dict[str, torch.Tensor],
    dev: dict[str, torch.Tensor],
    dev_masks: dict[str, torch.Tensor],
    num_classes: int,
    device: str,
    run_dir: Path,
) -> tuple[int, int, float]:
    weights = None
    if args.loss == "weighted":
        counts = torch.bincount(train["label"], minlength=num_classes).float()
        weights = (counts.sum() / (num_classes * counts)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    dataset = TensorDataset(train["tokens"], train["lengths"], train["image"], train["label"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    best_f1, best_epoch, best_state, history = -1.0, 0, None, []
    epochs = 1 if args.debug else MAX_EPOCHS
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loader, optimiser, loss_fn, args.modality_dropout, device
        )
        probs = score(model, dev, dev_masks, device)
        val_f1 = float(np.mean([macro_f1(dev["label"], p) for p in probs.values()]))
        val_loss = loss_fn(
            torch.log(torch.tensor(probs[COMPLETE], device=device).clamp_min(1e-9)),
            dev["label"].to(device),
        ).item()
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1}
        )
        print(f"epoch {epoch} loss {train_loss:.4f} val_f1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, encoding="utf-8")
    return len(history), best_epoch, best_f1


def save_predictions(
    frame: pd.DataFrame, probs: dict[str, np.ndarray], labels: list[str], path: Path
) -> None:
    parts = []
    for condition, values in probs.items():
        part = frame[["image_id", "tweet_id", "label"]].copy()
        part["condition"] = condition
        part["pred"] = [labels[i] for i in values.argmax(axis=1)]
        for i, name in enumerate(labels):
            part[f"prob_{name}"] = values[:, i]
        parts.append(part)
    pd.concat(parts).to_csv(path, index=False, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_id = make_run_id(args)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    set_seed(args.seed)
    device = pick_device()
    task = TASKS[args.part]
    labels = LABELS[task]
    print(f"run {run_id} device {device}")

    row = {
        "run_id": run_id,
        "part": args.part,
        "task": task,
        "stage": "part c" if args.part == "C" else "final training",
        "run_type": args.run_type,
        "model": model_name(args),
        "seed": args.seed,
        "batch_size": BATCH_SIZE,
        "device": device,
        "status": "failed",
        "cache_used": True,
    }
    if args.run_type != "final":
        row["stage"] = "development"

    tracker = start_tracker()
    try:
        frames = {split: load_split(task, split) for split in ["train", "dev"]}
        if args.run_type == "final":
            frames["test"] = load_split(task, "test")
        if args.debug:
            frames = {split: frame.head(DEBUG_ROWS) for split, frame in frames.items()}
        vocab = build_vocab(frames["train"]["tweet_text"].tolist())
        features = load_features()
        tensors = {s: to_tensors(f, vocab, features, labels) for s, f in frames.items()}
        conditions = CONDITIONS if args.part == "C" else [COMPLETE]
        eval_splits = [split for split in frames if split != "train"]
        masks = {}
        for split in eval_splits:
            all_masks = make_masks(len(frames[split]), split)
            masks[split] = {name: all_masks[name] for name in conditions}
        row["examples"] = len(frames["train"])
        row["fraction"] = len(frames["train"]) / ROW_COUNTS[task]["train"]

        if args.inputs == "majority":
            counts = torch.bincount(tensors["train"]["label"], minlength=len(labels)).float()
            prior = (counts / counts.sum()).numpy()
            prior[prior.argmax()] += 1e-6
            probs = {
                split: {name: np.tile(prior, (len(frames[split]), 1)) for name in masks[split]}
                for split in eval_splits
            }
            row |= {"epochs": 0, "selected_epoch": 0, "params": 0}
            row["val_macro_f1"] = macro_f1(tensors["dev"]["label"], probs["dev"][COMPLETE])
        else:
            indicators = args.part == "C" and not args.no_indicators
            model = Model(args.inputs, args.encoder, len(vocab), len(labels), indicators)
            model.to(device)
            epochs, best_epoch, best_f1 = fit(
                model,
                args,
                tensors["train"],
                tensors["dev"],
                masks["dev"],
                len(labels),
                device,
                run_dir,
            )
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            row |= {
                "epochs": epochs,
                "selected_epoch": best_epoch,
                "params": params,
                "val_macro_f1": best_f1,
            }
            torch.save({"model": model.state_dict(), "vocab": vocab}, run_dir / "best.pt")
            probs = {s: score(model, tensors[s], masks[s], device) for s in eval_splits}

        for split in eval_splits:
            path = run_dir / f"predictions_{split}.csv"
            save_predictions(frames[split], probs[split], labels, path)

        if "test" in probs:
            row["test_macro_f1"] = macro_f1(tensors["test"]["label"], probs["test"][COMPLETE])
            accuracy = accuracy_score(
                tensors["test"]["label"], probs["test"][COMPLETE].argmax(axis=1)
            )
            print(f"test macro_f1 {row['test_macro_f1']:.4f} accuracy {accuracy:.4f}")
        row["status"] = "early-stopped" if 0 < row["epochs"] < MAX_EPOCHS else "completed"
    except Exception:
        row["run_type"] = "failed"
        raise
    finally:
        log_run(tracker, row)


if __name__ == "__main__":
    main()
