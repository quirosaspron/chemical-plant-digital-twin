"""End-to-end Columna 4 pipeline: MESH physics generation -> Soft-Sensor ablation -> Sim-to-Real commissioning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.columna4_mesh import generate_columna4_datasets
from digital_twin.commissioning import run_sim_to_real_commissioning_benchmark
from digital_twin.config import DEFAULT_ARTIFACTS_DIR
from digital_twin.soft_sensor import train_and_ablate_soft_sensor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Columna 4 MESH + Soft-Sensor + Commissioning pipeline.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "columna4")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    paths = generate_columna4_datasets(
        out_dir=args.data_dir,
        system="methanol_water",
        n_nominal_runs=36,
        n_ood_runs=10,
        n_fouled_runs=8,
        hours=8.0,
    )
    train_and_ablate_soft_sensor(
        nom_csv=paths["nominal"],
        ood_csv=paths["ood"],
        fouled_csv=paths["fouled"],
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
    )
    run_sim_to_real_commissioning_benchmark(
        fouled_csv=paths["fouled"],
        artifacts_dir=args.artifacts_dir,
        adapt_hours=3.0,
    )


if __name__ == "__main__":
    main()
