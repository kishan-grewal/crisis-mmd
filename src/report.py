import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from data import LABELS, load_split, repair
from energy import RUNS_CSV, log_run, start_tracker

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
RUNS_DIR = Path("runs")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CONDITIONS = ["complete", "image_25", "image_50", "text_25", "text_50"]
PUBLISHED = {"text": (80.8, 70.4), "image": (83.3, 76.8), "fusion": (84.4, 78.4)}
NAMES = {
    "majority": "Majority",
    "image": "Image",
    "text-textcnn": "Text (TextCNN)",
    "text-bilstm": "Text (BiLSTM)",
    "fusion-textcnn": "Fusion (TextCNN)",
    "fusion-bilstm": "Fusion (BiLSTM)",
    "fusion-bilstm-weighted": "Fusion, class-weighted",
    "fusion-bilstm-md0.15": "Fusion, modality dropout",
    "fusion-bilstm-md0.15-noind": "Fusion, dropout, no indicators",
}

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "font.size": 10,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e3df",
        "axes.axisbelow": True,
    }
)


def display(model: str) -> str:
    return NAMES.get(model, model)


def final_runs(log: pd.DataFrame) -> pd.DataFrame:
    return log[(log["run_type"] == "final") & ~log["task"].isin(["features", "report"])]


def predictions(run_id: str, split: str = "test") -> pd.DataFrame:
    return pd.read_csv(RUNS_DIR / run_id / f"predictions_{split}.csv", dtype=str)


def scores(frame: pd.DataFrame, labels: list[str]) -> dict[str, float]:
    return {
        "macro_f1": f1_score(
            frame["label"], frame["pred"], labels=labels, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            frame["label"], frame["pred"], labels=labels, average="weighted", zero_division=0
        ),
        "accuracy": accuracy_score(frame["label"], frame["pred"]),
    }


def median_run(runs: pd.DataFrame) -> str:
    # chosen on validation only, before looking at test
    ordered = runs.sort_values("val_macro_f1")
    return ordered.iloc[len(ordered) // 2]["run_id"]


def mean_std(values: pd.Series) -> str:
    return (
        f"{values.mean():.4f} ± {values.std():.4f}" if len(values) > 1 else f"{values.mean():.4f}"
    )


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8")
    print(f"{name}\n{frame.to_string(index=False)}")


def part_table(runs: pd.DataFrame, part: str, labels: list[str]) -> pd.DataFrame:
    rows = []
    for model, group in runs[runs["part"] == part].groupby("model", sort=False):
        per_run = []
        for run_id in group["run_id"]:
            frame = predictions(run_id)
            frame = frame[frame["condition"] == "complete"]
            metrics = scores(frame, labels)
            if part == "A":
                p, r, _, _ = precision_recall_fscore_support(
                    frame["label"], frame["pred"], labels=["informative"], zero_division=0
                )
                metrics |= {"informative_precision": p[0], "informative_recall": r[0]}
            per_run.append(metrics)
        table = pd.DataFrame(per_run)
        row = {"model": display(model), "seeds": len(group)}
        row |= {column: mean_std(table[column]) for column in table.columns}
        row["val_macro_f1"] = mean_std(group["val_macro_f1"])
        row["selected_epoch"] = f"{group['selected_epoch'].mean():.1f}"
        row["params"] = int(group["params"].iloc[0])
        row["train_time_s"] = mean_std(group["runtime_s"])
        rows.append(row)
    return pd.DataFrame(rows)


def per_class(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = LABELS["humanitarian"]
    rows, rare = [], []
    for model, group in runs[runs["part"] == "B"].groupby("model", sort=False):
        per_seed = []
        correct = []
        for run_id in group["run_id"]:
            frame = predictions(run_id)
            p, r, f, _ = precision_recall_fscore_support(
                frame["label"], frame["pred"], labels=labels, zero_division=0
            )
            per_seed.append(pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f}))
            rare_rows = frame[frame["label"] == "affected_individuals"]
            correct.append((rare_rows["pred"] == rare_rows["label"]).sum())
        table = pd.concat(per_seed).groupby("class", sort=False)
        for name, values in table:
            rows.append(
                {
                    "model": display(model),
                    "class": name,
                    "precision": mean_std(values["precision"]),
                    "recall": mean_std(values["recall"]),
                    "f1": mean_std(values["f1"]),
                }
            )
        rare.append(
            {
                "model": display(model),
                "correct_per_seed": " ".join(str(c) for c in correct),
                "mean_correct_of_9": np.mean(correct),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(rare)


def part_c_table(runs: pd.DataFrame) -> pd.DataFrame:
    labels = LABELS["informative"]
    rows = []
    for _, run in runs[runs["part"] == "C"].iterrows():
        frame = predictions(run["run_id"])
        for condition, group in frame.groupby("condition"):
            f1 = scores(group, labels)["macro_f1"]
            rows.append({"model": run["model"], "condition": condition, "f1": f1})
    return pd.DataFrame(rows)


def published_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (binary, five) in PUBLISHED.items():
        row = {"model": name, "published_binary": binary, "published_five_class": five}
        for part, key, labels in [
            ("A", "accuracy_binary", LABELS["informative"]),
            ("B", "accuracy_five_class", LABELS["humanitarian"]),
        ]:
            group = runs[(runs["part"] == part) & runs["model"].str.startswith(name)]
            group = group[~group["model"].str.contains("weighted")]
            best = group.groupby("model")["val_macro_f1"].mean().idxmax()
            values = [
                scores(predictions(r), labels)["accuracy"] * 100
                for r in group[group["model"] == best]["run_id"]
            ]
            row[key] = f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_confusion(run_id: str, labels: list[str], title: str, name: str) -> None:
    frame = predictions(run_id)
    frame = frame[frame["condition"] == "complete"]
    matrix = confusion_matrix(frame["label"], frame["pred"], labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        RESULTS / f"confusion_{name}.csv", encoding="utf-8"
    )
    short = [label.replace("_", " ") for label in labels]
    size = 3.6 + len(labels) * 0.7
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            colour = "white" if rates[i, j] > 0.6 else "black"
            ax.text(j, i, matrix[i, j], ha="center", va="center", color=colour)
    ax.set_xticks(range(len(labels)), short, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES / f"confusion_{name}.png")
    plt.close(fig)


def plot_curves(run_ids: dict[str, str], name: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for (label, run_id), colour in zip(run_ids.items(), [BLUE, ORANGE, AQUA]):
        history = pd.read_csv(RUNS_DIR / run_id / "history.csv")
        axes[0].plot(history["epoch"], history["train_loss"], color=colour, lw=2, label=label)
        axes[0].plot(history["epoch"], history["val_loss"], color=colour, lw=2, ls="--")
        axes[1].plot(history["epoch"], history["val_f1"], color=colour, lw=2, label=label)
    axes[0].set_title(f"{title}: loss (solid train, dashed validation)", fontsize=10)
    axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation macro-F1", fontsize=10)
    axes[1].set_xlabel("Epoch")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"curves_{name}.png")
    plt.close(fig)


def plot_part_c(table: pd.DataFrame) -> None:
    series = list(table["model"].unique())
    labels = {
        series[0]: "Simple fusion",
        series[1]: "Modality dropout",
        series[2]: "Dropout, no indicators",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, modality in zip(axes, ["image", "text"]):
        conditions = ["complete", f"{modality}_25", f"{modality}_50"]
        for model, colour in zip(series, [BLUE, ORANGE, AQUA]):
            stats = table[table["model"] == model].groupby("condition")["f1"].agg(["mean", "std"])
            stats = stats.loc[conditions]
            ax.errorbar(
                [0, 25, 50],
                stats["mean"],
                yerr=stats["std"],
                color=colour,
                lw=2,
                marker="o",
                ms=6,
                capsize=3,
                label=labels[model],
            )
        ax.set_xticks([0, 25, 50], ["0%", "25%", "50%"])
        ax.set_xlabel(f"Test {modality} missing")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Fusion loses little when inputs go missing")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "part_c_missing.png")
    plt.close(fig)


def error_candidates_a(runs: pd.DataFrame, fusion_model: str, text_model: str) -> None:
    part_a = runs[runs["part"] == "A"]
    chosen = {
        "fusion": part_a[part_a["model"] == fusion_model],
        "text": part_a[part_a["model"] == text_model],
        "image": part_a[part_a["model"] == "image"],
    }
    tweets = load_split("informative", "test").set_index("image_id")
    merged = None
    for name, group in chosen.items():
        frame = predictions(median_run(group))[["image_id", "label", "pred"]]
        frame = frame.rename(columns={"pred": f"{name}_pred"})
        merged = frame if merged is None else merged.merge(frame.drop(columns="label"))
    fusion_right = merged["fusion_pred"] == merged["label"]
    text_right = merged["text_pred"] == merged["label"]
    image_right = merged["image_pred"] == merged["label"]
    merged["case"] = ""
    merged.loc[fusion_right & ~text_right & ~image_right, "case"] = "helps: both single wrong"
    merged.loc[fusion_right & (text_right ^ image_right), "case"] = "helps: one single wrong"
    merged.loc[~fusion_right & text_right & image_right, "case"] = "fails: both single right"
    merged.loc[~fusion_right & (text_right ^ image_right), "case"] = "fails: one single right"
    picked = merged[merged["case"] != ""].groupby("case").head(10).sort_values("case")
    picked["tweet_text"] = [repair(tweets.loc[i, "tweet_text"]) for i in picked["image_id"]]
    picked["image"] = [tweets.loc[i, "image"] for i in picked["image_id"]]
    picked.to_csv(RESULTS / "error_candidates_a.csv", index=False, encoding="utf-8")


def error_candidates_b(runs: pd.DataFrame) -> None:
    group = runs[(runs["part"] == "B") & runs["model"].str.endswith("weighted")]
    frame = predictions(median_run(group))
    wrong = frame[frame["label"] != frame["pred"]].copy()
    tweets = load_split("humanitarian", "test").set_index("image_id")
    counts = frame["label"].value_counts()
    wrong["class_size"] = wrong["label"].map(counts)
    wrong = wrong.sort_values("class_size").groupby("label").head(6)
    wrong = wrong[["image_id", "label", "pred", "class_size"]].copy()
    wrong["tweet_text"] = [repair(tweets.loc[i, "tweet_text"]) for i in wrong["image_id"]]
    wrong["image"] = [tweets.loc[i, "image"] for i in wrong["image_id"]]
    wrong.to_csv(RESULTS / "error_candidates_b.csv", index=False, encoding="utf-8")


def check_baselines(runs: pd.DataFrame) -> None:
    for part in ["A", "B"]:
        group = runs[runs["part"] == part]
        floor = group[group["model"] == "majority"]["test_macro_f1"].mean()
        assert group[group["model"] != "majority"]["test_macro_f1"].min() > floor


def save_tables(runs: pd.DataFrame) -> None:
    save_table(part_table(runs, "A", LABELS["informative"]), "part_a")
    save_table(part_table(runs, "B", LABELS["humanitarian"]), "part_b")
    classes, rare = per_class(runs)
    save_table(classes, "part_b_per_class")
    save_table(rare, "part_b_affected_individuals")
    save_table(published_table(runs), "published_comparison")

    missing = part_c_table(runs)
    summary = missing.groupby(["model", "condition"], sort=False)["f1"].apply(mean_std)
    part_c = summary.unstack()[CONDITIONS].reset_index()
    part_c["model"] = part_c["model"].map(display)
    save_table(part_c, "part_c")
    plot_part_c(missing)


def save_plots(part_a: pd.DataFrame, part_b: pd.DataFrame, models: dict[str, str]) -> None:
    fusion, text = models["fusion"], models["text"]
    plain, weighted = models["plain"], models["weighted"]
    for label, group, labels, name in [
        ("Part A fusion", part_a[part_a["model"] == fusion], "informative", "a_fusion"),
        ("Part B fusion", part_b[part_b["model"] == plain], "humanitarian", "b_fusion"),
        ("Part B weighted", part_b[part_b["model"] == weighted], "humanitarian", "b_weighted"),
    ]:
        plot_confusion(median_run(group), LABELS[labels], label, name)
    for runs, chosen, name, title in [
        (part_a, [text, "image", fusion], "a", "Part A"),
        (part_b, [plain, weighted], "b", "Part B"),
    ]:
        run_ids = {display(m): median_run(runs[runs["model"] == m]) for m in chosen}
        plot_curves(run_ids, name, title)


def copy_artefacts(
    runs: pd.DataFrame, part_a: pd.DataFrame, part_b: pd.DataFrame, models: dict[str, str]
) -> None:
    (RESULTS / "predictions").mkdir(exist_ok=True)
    (RESULTS / "checkpoints").mkdir(exist_ok=True)
    for run_id in runs["run_id"]:
        shutil.copy(
            RUNS_DIR / run_id / "predictions_test.csv",
            RESULTS / "predictions" / f"{run_id}.csv",
        )
    for name, group in [
        ("part_a.pt", part_a[part_a["model"] == models["fusion"]]),
        ("part_b.pt", part_b[part_b["model"] == models["weighted"]]),
    ]:
        shutil.copy(RUNS_DIR / median_run(group) / "best.pt", RESULTS / "checkpoints" / name)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    tracker = start_tracker()
    log = pd.read_csv(RUNS_CSV, encoding="utf-8")
    runs = final_runs(log)
    part_a = runs[runs["part"] == "A"]
    part_b = runs[runs["part"] == "B"]

    fusion_a = part_a[part_a["model"].str.startswith("fusion")]
    fusion = fusion_a.groupby("model")["val_macro_f1"].mean().idxmax()
    weighted = part_b[part_b["model"].str.endswith("weighted")]["model"].iloc[0]
    models = {
        "fusion": fusion,
        "text": fusion.replace("fusion", "text"),
        "weighted": weighted,
        "plain": weighted.replace("-weighted", ""),
    }

    check_baselines(runs)
    save_tables(runs)
    save_plots(part_a, part_b, models)
    error_candidates_a(runs, models["fusion"], models["text"])
    error_candidates_b(runs)
    copy_artefacts(runs, part_a, part_b, models)
    log_run(
        tracker,
        {
            "run_id": f"report-{len(log)}",
            "part": "A/B/C",
            "task": "report",
            "stage": "artefacts",
            "run_type": "final",
            "model": "none",
            "status": "completed",
            "cache_used": True,
        },
    )


if __name__ == "__main__":
    main()
