import pandas as pd

import train
from energy import RUNS_CSV

SEEDS = [0, 1, 2]
LEARNING_RATES = [3e-4, 1e-3, 3e-3]
MODALITY_DROPOUTS = [0.15, 0.3, 0.5]
FINISHED = ["completed", "early-stopped"]


def read_runs() -> pd.DataFrame:
    return pd.read_csv(RUNS_CSV, dtype={"run_id": str}, encoding="utf-8")


def run(flags: list[str], lr: float, seed: int, run_type: str) -> str:
    argv = flags + ["--lr", str(lr), "--seed", str(seed), "--run-type", run_type]
    run_id = train.make_run_id(train.parse_args(argv))
    runs = read_runs()
    if run_id in set(runs[runs["status"].isin(FINISHED)]["run_id"]):
        print(f"skipping {run_id}")
    else:
        train.main(argv)
    return run_id


def val_f1(run_ids: list[str]) -> float:
    runs = read_runs().drop_duplicates("run_id", keep="last").set_index("run_id")
    return runs.loc[run_ids, "val_macro_f1"].mean()


def run_seeds(flags: list[str], lr: float) -> list[str]:
    return [run(flags, lr, seed, "final") for seed in SEEDS]


def main() -> None:
    fusion = ["--inputs", "fusion"]

    # pick the learning rate on part a validation, seed 0
    trials = {lr: run(["--part", "A"] + fusion, lr, 0, "exploratory") for lr in LEARNING_RATES}
    lr = max(trials, key=lambda value: val_f1([trials[value]]))
    print(f"picked lr {lr}")

    part_a = ["--part", "A"]
    run(part_a + ["--inputs", "majority"], lr, 0, "final")
    run_seeds(part_a + ["--inputs", "text", "--encoder", "textcnn"], lr)
    run_seeds(part_a + ["--inputs", "text", "--encoder", "bilstm"], lr)
    run_seeds(part_a + ["--inputs", "image"], lr)
    textcnn = run_seeds(part_a + fusion + ["--encoder", "textcnn"], lr)
    bilstm = run_seeds(part_a + fusion + ["--encoder", "bilstm"], lr)
    encoder = "textcnn" if val_f1(textcnn) >= val_f1(bilstm) else "bilstm"
    print(f"picked encoder {encoder}")

    part_b = ["--part", "B", "--encoder", encoder]
    run(part_b + ["--inputs", "majority"], lr, 0, "final")
    run_seeds(part_b + ["--inputs", "text"], lr)
    run_seeds(part_b + ["--inputs", "image"], lr)
    run_seeds(part_b + fusion, lr)
    run_seeds(part_b + fusion + ["--loss", "weighted"], lr)

    # pick the modality dropout on part c validation, seed 0
    part_c = ["--part", "C", "--encoder", encoder] + fusion
    trials = {
        rate: run(part_c + ["--modality-dropout", str(rate)], lr, 0, "exploratory")
        for rate in MODALITY_DROPOUTS
    }
    rate = max(trials, key=lambda value: val_f1([trials[value]]))
    print(f"picked modality dropout {rate}")
    run_seeds(part_c, lr)
    run_seeds(part_c + ["--modality-dropout", str(rate)], lr)
    run_seeds(part_c + ["--modality-dropout", str(rate), "--no-indicators"], lr)


if __name__ == "__main__":
    main()
