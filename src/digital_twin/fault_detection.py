"""Real-time Statistical Process Control (EWMA + CUSUM) fault detection on GRU residuals."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from digital_twin.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_TEP_FAULTY_CSV,
    FEATURE_COLUMNS,
    TEP_SAMPLE_MINUTES,
)
from digital_twin.data import build_multistep_sequences, scaler_from_dict
from digital_twin.models import Seq2SeqQuantileGRU


# Standard Tennessee Eastman Process fault descriptions (IDV 1-20)
TEP_FAULT_DESCRIPTIONS: dict[int, str] = {
    1: "A/C feed ratio step change (B composition constant)",
    2: "B composition step change (A/C ratio constant)",
    3: "D feed temperature step change",
    4: "Reactor cooling water inlet temp step change",
    5: "Condenser cooling water inlet temp step change",
    6: "A feed loss (step)",
    7: "C header pressure loss (reduced availability)",
    8: "A, B, C feed composition random variation",
    9: "D feed temperature random variation",
    10: "C feed temperature random variation",
    11: "Reactor cooling water inlet temp random variation",
    12: "Condenser cooling water inlet temp random variation",
    13: "Reaction kinetics slow drift",
    14: "Reactor cooling water valve sticking",
    15: "Condenser cooling water valve sticking",
    16: "Unknown disturbance 16",
    17: "Unknown disturbance 17",
    18: "Unknown disturbance 18",
    19: "Unknown disturbance 19",
    20: "Unknown disturbance 20",
}


@dataclass(frozen=True)
class FaultAlert:
    """Output of a single EWMA + two-sided CUSUM step update."""

    residual_c: float
    z_score: float
    ewma: float
    ewma_limit: float
    cusum_pos: float
    cusum_neg: float
    cusum_limit: float
    ewma_alarm: bool
    cusum_alarm: bool
    alarm: bool
    severity: str  # "NORMAL" | "WARNING" | "ALARM"


class ResidualFaultDetector:
    """Online EWMA + two-sided CUSUM detector on 1-step GRU prediction residuals.

    Calibrated strictly on fault-free validation residuals (mean_c, std_c).
    - EWMA catches sustained small/medium process shifts rapidly.
    - Two-sided CUSUM catches slow drifts (e.g., kinetics drift, fouling, valve stiction).
    """

    def __init__(
        self,
        resid_mean_c: float,
        resid_std_c: float,
        ewma_lambda: float = 0.25,
        ewma_L: float = 3.2,
        cusum_k: float = 0.75,
        cusum_h: float = 6.0,
    ) -> None:
        self.resid_mean_c = float(resid_mean_c)
        self.resid_std_c = max(float(resid_std_c), 1e-4)
        self.ewma_lambda = ewma_lambda
        self.ewma_L = ewma_L
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h

        # Steady-state EWMA control limit in standardized units
        self.ewma_limit = float(
            ewma_L * np.sqrt(ewma_lambda / (2.0 - ewma_lambda))
        )
        self.reset()

    def reset(self) -> None:
        self._ewma = 0.0
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0

    def update(self, actual_temp_c: float, predicted_temp_c: float) -> FaultAlert:
        resid = float(actual_temp_c - predicted_temp_c)
        z = (resid - self.resid_mean_c) / self.resid_std_c

        self._ewma = self.ewma_lambda * z + (1.0 - self.ewma_lambda) * self._ewma
        self._cusum_pos = max(0.0, self._cusum_pos + z - self.cusum_k)
        self._cusum_neg = max(0.0, self._cusum_neg - z - self.cusum_k)

        ewma_alarm = abs(self._ewma) > self.ewma_limit
        cusum_alarm = (self._cusum_pos > self.cusum_h) or (self._cusum_neg > self.cusum_h)
        alarm = ewma_alarm or cusum_alarm

        if ewma_alarm and cusum_alarm:
            severity = "ALARM"
        elif alarm or abs(self._ewma) > 0.75 * self.ewma_limit:
            severity = "WARNING" if not alarm else "ALARM"
        else:
            severity = "NORMAL"

        return FaultAlert(
            residual_c=round(resid, 4),
            z_score=round(z, 3),
            ewma=round(self._ewma, 3),
            ewma_limit=round(self.ewma_limit, 3),
            cusum_pos=round(self._cusum_pos, 3),
            cusum_neg=round(self._cusum_neg, 3),
            cusum_limit=round(self.cusum_h, 3),
            ewma_alarm=ewma_alarm,
            cusum_alarm=cusum_alarm,
            alarm=alarm,
            severity=severity,
        )


def benchmark_tep_faults(
    faulty_csv: Path = DEFAULT_TEP_FAULTY_CSV,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    fault_onset_sample: int = 160,
) -> dict[str, Any]:
    """Evaluate EWMA + CUSUM fault detection across all 20 TEP fault modes.

    In TEP_Faulty_Testing, samples 1..160 are fault-free (used to measure False Alarm Rate)
    and faults are injected at sample 161..960 (used to measure Fault Detection Rate and
    Detection Delay).
    """
    meta_path = artifacts_dir / "multistep_metadata.json"
    weights_path = artifacts_dir / "seq2seq_quantile_gru.pt"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError("Train the multi-step Seq2SeqQuantileGRU first.")
    if not faulty_csv.exists():
        raise FileNotFoundError(
            f"Faulty TEP CSV not found at {faulty_csv}. Run scripts/extract_tep_faulty.py first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = meta["config"]
    lookback = int(cfg["lookback"])
    horizon = int(cfg["horizon_samples"])
    x_scaler = scaler_from_dict(meta["scalers"]["x"])
    y_scaler = scaler_from_dict(meta["scalers"]["y"])
    resid_stats = meta["val_residual_stats_1step"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Seq2SeqQuantileGRU(
        n_features=len(cfg["features"]),
        n_actuators=len(cfg["actuators"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    df = pd.read_csv(faulty_csv).sort_values(["faultNumber", "simulationRun", "sample"])
    results_per_fault: dict[str, Any] = {}
    all_fars: list[float] = []
    all_fdrs: list[float] = []
    all_delays: list[float] = []

    print(f"Benchmarking EWMA + CUSUM across {df['faultNumber'].nunique()} TEP fault modes on {device}...", flush=True)

    for fault_num, fault_df in df.groupby("faultNumber", sort=True):
        f_id = int(fault_num)
        run_fars: list[float] = []
        run_fdrs: list[float] = []
        run_delays: list[int] = []
        runs_detected = 0
        total_runs = 0

        for _, run_df in fault_df.groupby("simulationRun", sort=True):
            total_runs += 1
            run_df = run_df.reset_index(drop=True)
            X_run, U_run, y_run = build_multistep_sequences(
                run_df, x_scaler, y_scaler, lookback=lookback, horizon=horizon, features=FEATURE_COLUMNS
            )
            # Sample index corresponding to 1-step target y_run[:, 0]
            target_samples = run_df["sample"].to_numpy()[lookback : lookback + len(y_run)]

            with torch.no_grad():
                xb = torch.from_numpy(X_run).to(device)
                ub = torch.from_numpy(U_run).to(device)
                pred_scaled = model(xb, ub)[:, 0, 1].cpu().numpy()

            y_true_c = y_run[:, 0] * float(y_scaler.scale_[0]) + float(y_scaler.mean_[0])
            y_pred_c = pred_scaled * float(y_scaler.scale_[0]) + float(y_scaler.mean_[0])

            detector = ResidualFaultDetector(
                resid_mean_c=resid_stats["mean_c"],
                resid_std_c=resid_stats["std_c"],
            )
            alarms = np.zeros(len(y_true_c), dtype=bool)
            for i in range(len(y_true_c)):
                alarms[i] = detector.update(float(y_true_c[i]), float(y_pred_c[i])).alarm

            pre_mask = target_samples <= fault_onset_sample
            post_mask = target_samples > fault_onset_sample

            far = float(np.mean(alarms[pre_mask])) if np.any(pre_mask) else 0.0
            fdr = float(np.mean(alarms[post_mask])) if np.any(post_mask) else 0.0
            run_fars.append(far)
            run_fdrs.append(fdr)

            post_alarm_samples = target_samples[post_mask & alarms]
            if len(post_alarm_samples) > 0:
                runs_detected += 1
                run_delays.append(int(post_alarm_samples[0] - fault_onset_sample))

        mean_far = float(np.mean(run_fars))
        mean_fdr = float(np.mean(run_fdrs))
        mean_delay_samples = float(np.mean(run_delays)) if run_delays else None
        all_fars.append(mean_far)
        all_fdrs.append(mean_fdr)
        if mean_delay_samples is not None:
            all_delays.append(mean_delay_samples)

        results_per_fault[f"IDV_{f_id:02d}"] = {
            "fault_number": f_id,
            "description": TEP_FAULT_DESCRIPTIONS.get(f_id, f"TEP Fault {f_id}"),
            "runs_evaluated": total_runs,
            "runs_detected": runs_detected,
            "false_alarm_rate": round(mean_far, 4),
            "fault_detection_rate": round(mean_fdr, 4),
            "mean_delay_samples": round(mean_delay_samples, 2) if mean_delay_samples is not None else None,
            "mean_delay_minutes": round(mean_delay_samples * TEP_SAMPLE_MINUTES, 1)
            if mean_delay_samples is not None
            else None,
        }

    report = {
        "detector": "EWMA (lambda=0.25, L=3.2) + Two-Sided CUSUM (k=0.75, h=6.0)",
        "calibrated_on": "75 fault-free validation runs (1-step GRU residual)",
        "val_resid_std_c": resid_stats["std_c"],
        "fault_onset_sample": fault_onset_sample,
        "summary": {
            "fault_modes_evaluated": len(results_per_fault),
            "avg_false_alarm_rate": round(float(np.mean(all_fars)), 4),
            "avg_fault_detection_rate": round(float(np.mean(all_fdrs)), 4),
            "high_sensitivity_faults_gt80pct": [
                k for k, v in results_per_fault.items() if v["fault_detection_rate"] >= 0.80
            ],
            "avg_delay_minutes_detected": round(float(np.mean(all_delays)) * TEP_SAMPLE_MINUTES, 1)
            if all_delays
            else None,
        },
        "per_fault": results_per_fault,
    }

    out_path = artifacts_dir / "fault_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TEP Fault Detection Benchmark (Stripper-Only Sensors, EWMA + CUSUM) ===", flush=True)
    print(f"{'Fault':8s} | {'FAR':>7s} | {'FDR':>7s} | {'Delay (min)':>11s} | Description", flush=True)
    print("-" * 88, flush=True)
    for key, v in results_per_fault.items():
        delay_str = f"{v['mean_delay_minutes']:8.1f}" if v["mean_delay_minutes"] is not None else "     N/A"
        print(
            f"{key:8s} | {v['false_alarm_rate']*100:6.2f}% | {v['fault_detection_rate']*100:6.2f}% | "
            f"{delay_str:>11s} | {v['description']}",
            flush=True,
        )
    print(f"\nSaved fault benchmark report -> {out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark EWMA+CUSUM fault detector on TEP Faulty Testing.")
    parser.add_argument("--faulty-csv", type=Path, default=DEFAULT_TEP_FAULTY_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()
    benchmark_tep_faults(args.faulty_csv, args.artifacts_dir)


if __name__ == "__main__":
    main()
