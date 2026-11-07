import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from energy import RUNS_CSV
from report import AQUA, BLUE, FIGURES, ORANGE, RESULTS, display, final_runs, save_table

SCENARIOS = [("Measured", 1), ("Medium scale", 10), ("Large scale", 100)]
# one-off rapl reading: true energy was 1.21x to 1.67x the codecarbon estimate
ENERGY_HIGH = 1.67
STAGES = ["development", "final training", "evaluation", "part c", "artefacts"]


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
    ax.bar_label(ax.containers[0], fmt="%.4f", padding=4)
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
        ax.scatter(wh, group["macro_f1"], s=70, color=colour, label=f"Part {part}")
    best = table.loc[table.groupby("part")["macro_f1"].idxmax()]
    for _, row in best.iterrows():
        ax.annotate(
            display(row["model"]),
            (row["energy_kwh"] * 1000, row["macro_f1"]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Energy across seeds (Wh)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Performance against energy, per model")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "env_f1_vs_energy.png")
    plt.close(fig)


def activity_table(log: pd.DataFrame) -> pd.DataFrame:
    counts = log["run_type"].value_counts().rename_axis("run_type").reset_index(name="runs")
    counts["epochs"] = [log[log["run_type"] == t]["epochs"].sum() for t in counts["run_type"]]
    counts["runtime_s"] = [log[log["run_type"] == t]["runtime_s"].sum() for t in counts["run_type"]]
    return counts


def main() -> None:
    log = pd.read_csv(RUNS_CSV, encoding="utf-8")
    stages = stage_table(log)
    models = model_table(final_runs(log))
    scaling = scaling_table(log)
    save_table(stages, "env_stages")
    save_table(models, "env_models")
    save_table(scaling, "env_scaling")
    save_table(activity_table(log), "env_activity")

    failed = log[log["status"] == "failed"]["energy_kwh"].sum()
    training = log[log["stage"].isin(["final training", "part c"])]["energy_kwh"].sum()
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
    shutil.copy(RUNS_CSV, RESULTS / "runs.csv")


if __name__ == "__main__":
    main()
