from pathlib import Path

import pandas as pd
from codecarbon import OfflineEmissionsTracker

RUNS_CSV = Path("runs/runs.csv")
COLUMNS = [
    "run_id", "part", "task", "stage", "run_type", "model", "seed", "examples", "fraction",
    "epochs", "selected_epoch", "batch_size", "params", "cpu", "gpu", "device", "ram_gb",
    "runtime_s", "energy_kwh", "carbon_g_per_kwh", "carbon_source", "emissions_kg",
    "val_macro_f1", "test_macro_f1", "status", "cache_used", "rerun_reason",
]  # fmt: skip


def start_tracker() -> OfflineEmissionsTracker:
    tracker = OfflineEmissionsTracker(
        country_iso_code="GBR",
        measure_power_secs=1,
        save_to_file=False,
        log_level="error",
        tracking_mode="machine",
        force_mode_cpu_load=True,
    )
    tracker.start()
    return tracker


def log_run(tracker: OfflineEmissionsTracker, row: dict) -> None:
    tracker.stop()
    data = tracker.final_emissions_data
    row |= {
        "cpu": data.cpu_model,
        "gpu": data.gpu_model,
        "ram_gb": data.ram_total_size,
        "runtime_s": data.duration,
        "energy_kwh": data.energy_consumed,
        "carbon_g_per_kwh": data.emissions / data.energy_consumed * 1000,
        "carbon_source": "codecarbon offline, GBR annual average",
        "emissions_kg": data.emissions,
    }
    RUNS_CSV.parent.mkdir(exist_ok=True)
    frame = pd.DataFrame([row]).reindex(columns=COLUMNS)
    frame.to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False, encoding="utf-8")
    print(
        f"run {row['run_id']} {row['status']} {data.duration:.1f}s {data.energy_consumed:.6f} kWh"
    )
