"""Extract the 8 stripper channels + fault labels from TEP_Faulty_Testing.RData without full-table RAM blowup."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyreadr._pyreadr_parser import PyreadrParser

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RDATA = ROOT / "TEP" / "TEP data" / "TEP_Faulty_Testing.RData"
DEFAULT_OUT = ROOT / "TEP" / "stripper_faulty_test.csv"

RENAME_MAP = {
    "faultNumber": "faultNumber",
    "simulationRun": "simulationRun",
    "sample": "sample",
    "xmeas_14": "sep_underflow",
    "xmeas_15": "stripper_level",
    "xmeas_16": "stripper_pressure",
    "xmeas_17": "stripper_underflow",
    "xmeas_18": "stripper_temp",
    "xmeas_19": "stripper_steam_flow",
    "xmv_8": "stripper_liquid_valve",
    "xmv_9": "stripper_steam_valve",
}


def extract_faulty_stripper(rdata_path: Path, out_csv: Path, max_runs_per_fault: int = 10) -> None:
    print(f"Parsing {rdata_path} (column-filtered to 11 stripper/fault columns)...")
    parser = PyreadrParser()
    parser.parse(str(rdata_path))
    table = parser.table_data[0]
    table._consolidate_names()

    name_to_idx = {name: idx for idx, name in table.final_names.items()}
    missing = set(RENAME_MAP) - set(name_to_idx)
    if missing:
        raise ValueError(f"Missing columns in RData: {sorted(missing)}")

    sim_run = np.asarray(table.columns[name_to_idx["simulationRun"]])
    mask = sim_run <= max_runs_per_fault

    filtered = {}
    for src_col, dst_col in RENAME_MAP.items():
        arr = np.asarray(table.columns[name_to_idx[src_col]])
        filtered[dst_col] = arr[mask]

    df = pd.DataFrame(filtered)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(
        f"Saved {len(df):,} rows ({df['faultNumber'].nunique()} fault modes x "
        f"{max_runs_per_fault} runs) -> {out_csv}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TEP faulty stripper benchmark CSV.")
    parser.add_argument("--rdata", type=Path, default=DEFAULT_RDATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-runs", type=int, default=10)
    args = parser.parse_args()
    extract_faulty_stripper(args.rdata, args.out, args.max_runs)


if __name__ == "__main__":
    main()
