import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

DATA_DIR = Path("data")
TSV_DIR = DATA_DIR / "task_data"
CACHE_PATH = Path("cache/resnet18_features.pt")
MAX_TOKENS = 64
MIN_COUNT = 2
PAD, UNK = 0, 1
SPLITS = ["train", "dev", "test"]
ROW_COUNTS = {
    "informative": {"train": 9601, "dev": 1573, "test": 1534},
    "humanitarian": {"train": 6126, "dev": 998, "test": 955},
}
LABELS = {
    "informative": ["informative", "not_informative"],
    "humanitarian": [
        "affected_individuals",
        "infrastructure_and_utility_damage",
        "rescue_volunteering_or_donation_effort",
        "other_relevant_information",
        "not_humanitarian",
    ],
}
LABEL_MERGES = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}
URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")
TOKEN = re.compile(r"<url>|<user>|#?\w+|[!?]")


def read_tsv(task: str, split: str) -> pd.DataFrame:
    frame = pd.read_csv(
        TSV_DIR / f"task_{task}_text_img_agreed_lab_{split}.tsv",
        sep="\t",
        dtype=str,
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
        keep_default_na=False,
    )
    assert len(frame) == ROW_COUNTS[task][split], f"{task} {split} has {len(frame)} rows"
    return frame


def load_split(task: str, split: str) -> pd.DataFrame:
    frame = read_tsv(task, split)
    frame["label"] = frame["label"].replace(LABEL_MERGES)
    assert set(frame["label"]) == set(LABELS[task])
    excluded = pd.read_csv(DATA_DIR / "excluded_images.csv", dtype=str, encoding="utf-8")
    return frame[~frame["image_id"].isin(excluded["image_id"])].reset_index(drop=True)


def repair(text: str) -> str:
    # some tweets are utf-8 that was decoded as cp1252
    try:
        return text.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return text


def tokenise(text: str) -> list[str]:
    text = URL.sub(" <url> ", repair(text).lower())
    return TOKEN.findall(MENTION.sub(" <user> ", text))[:MAX_TOKENS]


def build_vocab(texts: list[str]) -> dict[str, int]:
    counts = Counter(token for text in texts for token in tokenise(text))
    kept = [token for token, count in counts.most_common() if count >= MIN_COUNT]
    return {"<pad>": PAD, "<unk>": UNK} | {token: i + 2 for i, token in enumerate(kept)}


def encode(texts: list[str], vocab: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.full((len(texts), MAX_TOKENS), PAD)
    lengths = torch.ones(len(texts), dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [vocab.get(token, UNK) for token in tokenise(text)] or [UNK]
        tokens[i, : len(ids)] = torch.tensor(ids)
        lengths[i] = len(ids)
    return tokens, lengths


def load_features() -> dict[str, torch.Tensor]:
    cache = torch.load(CACHE_PATH)
    return dict(zip(cache["image_ids"], cache["features"]))


def to_tensors(
    frame: pd.DataFrame,
    vocab: dict[str, int],
    features: dict[str, torch.Tensor],
    labels: list[str],
) -> dict[str, torch.Tensor]:
    tokens, lengths = encode(frame["tweet_text"].tolist(), vocab)
    return {
        "tokens": tokens,
        "lengths": lengths,
        "image": torch.stack([features[image_id] for image_id in frame["image_id"]]),
        "label": torch.tensor([labels.index(label) for label in frame["label"]]),
    }
