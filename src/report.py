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
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CONDITIONS = ["complete", "image_25", "image_50", "text_25", "text_50"]
PUBLISHED = {"text": (80.8, 70.4), "image": (83.3, 76.8), "fusion": (84.4, 78.4)}
SCENARIOS = [("Measured", 1), ("Medium scale", 10), ("Large scale", 100)]
# one-off rapl reading: true energy was 1.21x to 1.67x the codecarbon estimate
ENERGY_HIGH = 1.67
STAGES = ["development", "final training", "evaluation", "part c", "artefacts"]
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
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 160,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def display(model: str) -> str:
    return NAMES.get(model, model)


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
            colour = "white" if rates[i, j] > 0.6 else INK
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


def error_candidates(runs: pd.DataFrame, fusion_model: str, text_model: str) -> None:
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


def stage_table(log: pd.DataFrame) -> pd.DataFrame:
    total = log["energy_kwh"].sum()
    rows = []
    for stage in STAGES:
        group = log[log["stage"] == stage]
        note = ""
        if stage == "evaluation":
            note = "not tracked separately: inside each training run"
        if stage == "development":
            note = "includes feature extraction and 2 reconstructed runs"
        rows.append(
            {
                "stage": stage,
                "runs": len(group),
                "runtime_s": round(group["runtime_s"].sum(), 1),
                "energy_kwh": group["energy_kwh"].sum(),
                "emissions_kg": group["emissions_kg"].sum(),
                "share": group["energy_kwh"].sum() / total,
                "notes": note,
            }
        )
    rows.append(
        {
            "stage": "total",
            "runs": len(log),
            "runtime_s": round(log["runtime_s"].sum(), 1),
            "energy_kwh": total,
            "emissions_kg": log["emissions_kg"].sum(),
            "share": 1.0,
            "notes": f"plausible range up to {ENERGY_HIGH}x this",
        }
    )
    return pd.DataFrame(rows)


def model_table(runs: pd.DataFrame) -> pd.DataFrame:
    learned = runs[runs["model"] != "majority"]
    table = (
        learned.groupby(["part", "model"], sort=False)
        .agg(
            seeds=("seed", "size"),
            macro_f1=("test_macro_f1", "mean"),
            energy_kwh=("energy_kwh", "sum"),
            emissions_kg=("emissions_kg", "sum"),
        )
        .reset_index()
    )
    table["f1_per_kwh"] = table["macro_f1"] / table["energy_kwh"]
    table["f1_per_kg"] = table["macro_f1"] / table["emissions_kg"]
    notes, marginal = [], []
    for _, row in table.iterrows():
        peers = table[(table["part"] == row["part"]) & (table["model"] != row["model"])]
        beaten = peers[
            (peers["energy_kwh"] <= row["energy_kwh"]) & (peers["macro_f1"] >= row["macro_f1"])
        ]
        notes.append(f"dominated by {beaten['model'].iloc[0]}" if len(beaten) else "not dominated")
        base = table[table["part"] == row["part"]].sort_values("energy_kwh").iloc[0]
        gain = (row["macro_f1"] - base["macro_f1"]) * 100
        extra = row["emissions_kg"] - base["emissions_kg"]
        marginal.append(extra / gain if gain > 0 else np.nan)
    table["marginal_kg_per_f1_point"] = marginal
    table["interpretation"] = notes
    return table


def scaling_table(log: pd.DataFrame) -> pd.DataFrame:
    carbon = log["emissions_kg"].sum() / log["energy_kwh"].sum()
    fixed = log[log["stage"] == "artefacts"]["energy_kwh"].sum()
    features = log[log["task"] == "features"]["energy_kwh"].sum()
    experiments = log["energy_kwh"].sum() - fixed - features
    rows = []
    for name, scale in SCENARIOS:
        energy = fixed + (features + experiments) * scale
        rows.append(
            {
                "scenario": name,
                "dataset": f"{scale}x",
                "runs": len(log) if scale == 1 else f"same ({len(log)})",
                "fixed_kwh": fixed,
                "data_dependent_kwh": features * scale,
                "experiment_dependent_kwh": experiments * scale,
                "energy_kwh": energy,
                "energy_high_kwh": energy * ENERGY_HIGH,
                "emissions_kg": energy * carbon,
                "assumptions": "same epochs, seeds and hardware; artefact cost held fixed",
            }
        )
    return pd.DataFrame(rows)


def bar(labels: list[str], values: list[float], title: str, xlabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(labels) + 1.4))
    ax.barh(labels, values, color=BLUE, height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.bar_label(ax.containers[0], fmt="%.4f", padding=4, color=INK)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def plot_efficiency(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for part, colour in zip(["A", "B", "C"], [BLUE, ORANGE, AQUA]):
        group = table[table["part"] == part]
        wh = group["energy_kwh"] * 1000
        ax.scatter(
            wh, group["macro_f1"], s=70, color=colour, edgecolor=SURFACE, lw=2, label=f"Part {part}"
        )
    best = table.loc[table.groupby("part")["macro_f1"].idxmax()]
    for _, row in best.iterrows():
        ax.annotate(
            display(row["model"]),
            (row["energy_kwh"] * 1000, row["macro_f1"]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=MUTED,
        )
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Energy across seeds (Wh)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Performance against energy, per model")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "env_f1_vs_energy.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    tracker = start_tracker()
    log = pd.read_csv(RUNS_CSV, encoding="utf-8")
    runs = log[(log["run_type"] == "final") & (log["task"] != "features")]
    runs = runs[runs["task"] != "report"]
    learned = runs[runs["model"] != "majority"]

    # every learned model must beat the majority baseline
    for part in ["A", "B"]:
        group = runs[runs["part"] == part]
        floor = group[group["model"] == "majority"]["test_macro_f1"].mean()
        assert group[group["model"] != "majority"]["test_macro_f1"].min() > floor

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

    fusion_a = learned[(learned["part"] == "A") & learned["model"].str.startswith("fusion")]
    fusion_model = fusion_a.groupby("model")["val_macro_f1"].mean().idxmax()
    text_model = fusion_model.replace("fusion", "text")
    part_a = runs[runs["part"] == "A"]
    part_b = runs[runs["part"] == "B"]
    weighted = part_b[part_b["model"].str.endswith("weighted")]["model"].iloc[0]
    plain = weighted.replace("-weighted", "")
    for label, group, labels, name in [
        ("Part A fusion", part_a[part_a["model"] == fusion_model], "informative", "a_fusion"),
        ("Part B fusion", part_b[part_b["model"] == plain], "humanitarian", "b_fusion"),
        ("Part B weighted", part_b[part_b["model"] == weighted], "humanitarian", "b_weighted"),
    ]:
        plot_confusion(median_run(group), LABELS[labels], label, name)

    plot_curves(
        {
            display(model): median_run(part_a[part_a["model"] == model])
            for model in [text_model, "image", fusion_model]
        },
        "a",
        "Part A",
    )
    plot_curves(
        {
            display(model): median_run(part_b[part_b["model"] == model])
            for model in [plain, weighted]
        },
        "b",
        "Part B",
    )
    error_candidates(runs, fusion_model, text_model)

    stages = stage_table(log)
    models = model_table(runs)
    scaling = scaling_table(log)
    save_table(stages, "env_stages")
    save_table(models, "env_models")
    save_table(scaling, "env_scaling")
    failed = log[log["status"] == "failed"]["energy_kwh"].sum()
    training = log[log["stage"].isin(["final training", "part c"])]["energy_kwh"].sum()
    counts = log["run_type"].value_counts().rename_axis("run_type").reset_index(name="runs")
    counts["epochs"] = [log[log["run_type"] == t]["epochs"].sum() for t in counts["run_type"]]
    counts["runtime_s"] = [log[log["run_type"] == t]["runtime_s"].sum() for t in counts["run_type"]]
    save_table(counts, "env_activity")
    print(f"wasted compute ratio {failed / training:.4f}")

    used = stages[(stages["stage"] != "total") & (stages["runs"] > 0)]
    bar(
        used["stage"].str.capitalize().tolist(),
        (used["energy_kwh"] * 1000).tolist(),
        "Energy by workflow stage",
        "Energy (Wh)",
        "env_stages",
    )
    bar(
        [f"{row['part']}: {display(row['model'])}" for _, row in models.iterrows()],
        (models["energy_kwh"] * 1000).tolist(),
        "Energy by model, summed over seeds",
        "Energy (Wh)",
        "env_models",
    )
    bar(
        [f"{row['dataset']} dataset" for _, row in scaling.iterrows()],
        scaling["energy_kwh"].tolist(),
        "Projected energy at larger dataset sizes",
        "Energy (kWh)",
        "env_scaling",
    )
    plot_efficiency(models)

    (RESULTS / "predictions").mkdir(exist_ok=True)
    (RESULTS / "checkpoints").mkdir(exist_ok=True)
    for run_id in runs["run_id"]:
        shutil.copy(
            RUNS_DIR / run_id / "predictions_test.csv",
            RESULTS / "predictions" / f"{run_id}.csv",
        )
    for name, group in [
        ("part_a.pt", part_a[part_a["model"] == fusion_model]),
        ("part_b.pt", part_b[part_b["model"] == weighted]),
    ]:
        shutil.copy(RUNS_DIR / median_run(group) / "best.pt", RESULTS / "checkpoints" / name)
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
    shutil.copy(RUNS_CSV, RESULTS / "runs.csv")


if __name__ == "__main__":
    main()
