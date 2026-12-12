"""IIoT Signal Conditioning (Kalman + MAD Outlier Rejection + Watchdogs) & ESP32 Noise Benchmark.

Grounded in both hardware datasheets and empirical benchtop telemetry logged in
`esp32 code/planta_destilacion.db` (PT100/MAX31865, ADS1115, JSN-SR04T, YF-B10-S).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from digital_twin.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_TEP_CSV,
    FEATURE_COLUMNS,
    LEGACY_ESP32_DB_PATH,
    PT100_FAULT_SENTINEL,
)
from digital_twin.data import load_stripper_dataframe, scaler_from_dict
from digital_twin.fault_detection import ResidualFaultDetector
from digital_twin.models import Seq2SeqQuantileGRU


@dataclass(frozen=True)
class ChannelProfile:
    """Physical sensor conditioning parameters for one ESP32 channel."""

    name: str
    valid_min: float
    valid_max: float
    max_slew_per_step: float
    kalman_q: float  # process noise variance
    kalman_r: float  # measurement noise variance
    reject_zero_dropout: bool = False


DEFAULT_CHANNEL_PROFILES: dict[str, ChannelProfile] = {
    # PT100 3-wire + MAX31865 (15-bit ~0.03 C res, sigma ~0.05 C, emits -999 on fault)
    "stripper_temp": ChannelProfile(
        name="stripper_temp",
        valid_min=-50.0,
        valid_max=300.0,
        max_slew_per_step=1.2,
        kalman_q=0.015,
        kalman_r=0.04,
    ),
    # ADS1115 16-bit + 0.5-4.5V pressure transducer (rail ripple + I2C noise)
    "stripper_pressure": ChannelProfile(
        name="stripper_pressure",
        valid_min=0.0,
        valid_max=5000.0,
        max_slew_per_step=25.0,
        kalman_q=2.0,
        kalman_r=6.0,
    ),
    # JSN-SR04T ultrasonic level (observed 0.0 echo dropouts + acoustic multipath spikes)
    "stripper_level": ChannelProfile(
        name="stripper_level",
        valid_min=1.0,
        valid_max=1000.0,
        max_slew_per_step=4.0,
        kalman_q=0.20,
        kalman_r=1.50,
        reject_zero_dropout=True,
    ),
    # YF-B10-S Hall-effect flow sensor (pulse quantization at 1 Hz)
    "sep_underflow": ChannelProfile(
        name="sep_underflow",
        valid_min=0.0,
        valid_max=200.0,
        max_slew_per_step=4.5,
        kalman_q=0.20,
        kalman_r=0.80,
    ),
}


@dataclass(frozen=True)
class ChannelHealth:
    channel: str
    status: str  # "OK" | "DEGRADED" | "STALE" | "FAULT"
    raw_value: float
    filtered_value: float
    rejected_count: int
    total_count: int
    age_seconds: float


class ScalarKalmanFilter:
    """1D scalar Kalman filter with MAD spike rejection and rate-of-change limiting."""

    def __init__(self, profile: ChannelProfile, window_size: int = 7) -> None:
        self.profile = profile
        self._window: deque[float] = deque(maxlen=window_size)
        self._x_est: float | None = None
        self._p_est: float = 1.0
        self.total_count = 0
        self.rejected_count = 0
        self.last_valid_ts: float = 0.0

    def reset(self) -> None:
        self._window.clear()
        self._x_est = None
        self._p_est = 1.0
        self.total_count = 0
        self.rejected_count = 0
        self.last_valid_ts = 0.0

    def update(self, raw_value: float, now_ts: float | None = None) -> tuple[float, bool]:
        """Filter one sample. Returns (filtered_value, was_rejected_or_clamped)."""
        ts = now_ts if now_ts is not None else time.time()
        self.total_count += 1
        p = self.profile

        # 1. Hard sentinel / range / dropout check
        is_invalid = (
            not np.isfinite(raw_value)
            or raw_value <= PT100_FAULT_SENTINEL + 1.0
            or (p.reject_zero_dropout and raw_value <= 0.0)
            or not (p.valid_min <= raw_value <= p.valid_max)
        )
        if is_invalid:
            self.rejected_count += 1
            fallback = self._x_est if self._x_est is not None else raw_value
            return fallback, True

        # 2. Median Absolute Deviation (MAD) acoustic/EMI spike gate
        rejected = False
        val = float(raw_value)
        if len(self._window) >= 5:
            arr = np.asarray(self._window, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            sigma_rob = max(1.4826 * mad, p.max_slew_per_step * 0.25)
            if abs(val - med) > 4.5 * sigma_rob:
                self.rejected_count += 1
                rejected = True
                val = med

        # 3. Rate-of-change limiter
        if self._x_est is not None and abs(val - self._x_est) > p.max_slew_per_step:
            val = self._x_est + np.sign(val - self._x_est) * p.max_slew_per_step
            rejected = True

        self._window.append(val)
        self.last_valid_ts = ts

        # 4. 1D Kalman predict + update
        if self._x_est is None:
            self._x_est = val
            self._p_est = p.kalman_r
        else:
            p_pred = self._p_est + p.kalman_q
            k_gain = p_pred / (p_pred + p.kalman_r)
            self._x_est = self._x_est + k_gain * (val - self._x_est)
            self._p_est = (1.0 - k_gain) * p_pred

        return float(self._x_est), rejected


class SensorConditioner:
    """Multi-channel IIoT signal conditioning bank with per-node staleness watchdogs."""

    def __init__(
        self,
        profiles: dict[str, ChannelProfile] | None = None,
        stale_timeout_sec: float = 30.0,
    ) -> None:
        self.profiles = profiles or DEFAULT_CHANNEL_PROFILES
        self.stale_timeout_sec = stale_timeout_sec
        self.filters = {name: ScalarKalmanFilter(prof) for name, prof in self.profiles.items()}

    def reset(self) -> None:
        for f in self.filters.values():
            f.reset()

    def process_row(
        self, row: dict[str, float], now_ts: float | None = None
    ) -> tuple[dict[str, float], dict[str, ChannelHealth]]:
        """Condition the 4 instrumented ESP32 channels and return cleaned row + health map."""
        ts = now_ts if now_ts is not None else time.time()
        cleaned = dict(row)
        health: dict[str, ChannelHealth] = {}

        for ch_name, filt in self.filters.items():
            if ch_name not in row:
                continue
            raw_val = float(row[ch_name])
            # Preserve PT100 -999.0 fault sentinel so hard safety interlock still trips
            if ch_name == "stripper_temp" and raw_val <= PT100_FAULT_SENTINEL + 1.0:
                filt.rejected_count += 1
                filt.total_count += 1
                cleaned[ch_name] = raw_val
                health[ch_name] = ChannelHealth(
                    channel=ch_name,
                    status="FAULT",
                    raw_value=raw_val,
                    filtered_value=raw_val,
                    rejected_count=filt.rejected_count,
                    total_count=filt.total_count,
                    age_seconds=0.0,
                )
                continue

            filtered_val, rejected = filt.update(raw_val, now_ts=ts)
            cleaned[ch_name] = filtered_val
            age = 0.0 if filt.last_valid_ts == 0.0 else max(0.0, ts - filt.last_valid_ts)
            if age > self.stale_timeout_sec:
                status = "STALE"
            elif rejected:
                status = "DEGRADED"
            else:
                status = "OK"

            health[ch_name] = ChannelHealth(
                channel=ch_name,
                status=status,
                raw_value=raw_val,
                filtered_value=round(filtered_val, 4),
                rejected_count=filt.rejected_count,
                total_count=filt.total_count,
                age_seconds=round(age, 1),
            )

        return cleaned, health


def inspect_empirical_esp32_db(db_path: Path = LEGACY_ESP32_DB_PATH) -> dict[str, Any]:
    """Extract empirical noise & dropout statistics from the user's benchtop ESP32 SQLite logs."""
    if not db_path.exists():
        return {"found": False, "path": str(db_path)}

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT sensor_topic, valor FROM lecturas_sensores ORDER BY id ASC"
        ).fetchall()

    by_topic: dict[str, list[float]] = {}
    for topic, val in rows:
        by_topic.setdefault(topic, []).append(float(val))

    stats: dict[str, Any] = {"found": True, "path": str(db_path), "total_rows": len(rows), "topics": {}}
    for topic, vals in by_topic.items():
        arr = np.asarray(vals, dtype=np.float64)
        zero_rate = float(np.mean(arr == 0.0))
        nonzero = arr[arr > 0.0]
        # Compute local jitter on consecutive non-zero readings
        if len(nonzero) > 2:
            diffs = np.diff(nonzero)
            mad_jitter = float(1.4826 * np.median(np.abs(diffs - np.median(diffs))))
        else:
            mad_jitter = 0.0
        stats["topics"][topic] = {
            "count": int(len(arr)),
            "zero_dropout_rate": round(zero_rate, 4),
            "nonzero_mean": round(float(np.mean(nonzero)), 3) if len(nonzero) else 0.0,
            "nonzero_std": round(float(np.std(nonzero)), 3) if len(nonzero) else 0.0,
            "robust_step_jitter": round(mad_jitter, 4),
        }
    return stats


def inject_esp32_hardware_noise(
    run_df: np.ndarray,
    rng: np.random.Generator,
    ultrasonic_dropout_prob: float = 0.12,
    ultrasonic_spike_prob: float = 0.03,
) -> np.ndarray:
    """Corrupt clean TEP channels with realistic datasheet + empirical ESP32 noise.

    Channels:
      0: stripper_temp      -> PT100/MAX31865 (sigma=0.12 C thermal/EMI + 0.03 C quantization)
      1: stripper_pressure  -> ADS1115 + 0.5-4.5V rail ripple (sigma=3.5 kPa)
      2: stripper_level     -> JSN-SR04T ultrasonic (sigma=0.8 cm + echo 0.0 dropouts + multipath spikes)
      3: sep_underflow      -> YF-B10-S Hall-effect (sigma=0.45 L/min pulse quantization)
    """
    noisy = run_df.copy()
    n = len(noisy)

    # PT100 / MAX31865
    noisy[:, 0] += rng.normal(0.0, 0.12, size=n)
    noisy[:, 0] = np.round(noisy[:, 0] / 0.03125) * 0.03125

    # ADS1115 pressure
    noisy[:, 1] += rng.normal(0.0, 3.5, size=n)

    # JSN-SR04T ultrasonic level: Gaussian + multipath spikes + empirical 0.0 echo dropouts
    noisy[:, 2] += rng.normal(0.0, 0.8, size=n)
    spike_mask = rng.random(n) < ultrasonic_spike_prob
    noisy[spike_mask, 2] += rng.choice([-18.0, 22.0], size=int(np.sum(spike_mask)))
    dropout_mask = rng.random(n) < ultrasonic_dropout_prob
    noisy[dropout_mask, 2] = 0.0

    # YF-B10-S Hall flow
    noisy[:, 3] += rng.normal(0.0, 0.45, size=n)
    noisy[:, 3] = np.maximum(0.0, noisy[:, 3])

    return noisy


def run_esp32_noise_benchmark(
    csv_path: Path = DEFAULT_TEP_CSV,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    db_path: Path = LEGACY_ESP32_DB_PATH,
    n_runs: int = 20,
) -> dict[str, Any]:
    """Compare Raw Noisy ESP32 Stream vs. Kalman+MAD Conditioned Stream on held-out TEP runs."""
    meta_path = artifacts_dir / "multistep_metadata.json"
    weights_path = artifacts_dir / "seq2seq_quantile_gru.pt"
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

    empirical_db = inspect_empirical_esp32_db(db_path)
    df = load_stripper_dataframe(csv_path)
    test_runs = meta["test_run_ids"][:n_runs]
    rng = np.random.default_rng(42)

    def eval_stream(raw_arr: np.ndarray, true_arr: np.ndarray) -> tuple[float, float, float]:
        x_sc = x_scaler.transform(raw_arr).astype(np.float32)
        n_win = len(raw_arr) - lookback - horizon + 1
        h_idx = np.arange(lookback)[None, :] + np.arange(n_win)[:, None]
        f_idx = np.arange(horizon)[None, :] + (np.arange(n_win) + lookback)[:, None]
        X_w = x_sc[h_idx]
        U_w = x_sc[f_idx][:, :, [6, 7]]
        y_true_c = true_arr[f_idx, 0]

        with torch.no_grad():
            q_sc = model(torch.from_numpy(X_w).to(device), torch.from_numpy(U_w).to(device)).cpu().numpy()
        y_pred_c = q_sc[:, :, 1] * float(y_scaler.scale_[0]) + float(y_scaler.mean_[0])

        rmse_1 = float(np.sqrt(np.mean((y_true_c[:, 0] - y_pred_c[:, 0]) ** 2)))
        rmse_10 = float(np.sqrt(np.mean((y_true_c[:, -1] - y_pred_c[:, -1]) ** 2)))

        # Measure false alarm rate on fault-free run under this noise regime
        det = ResidualFaultDetector(resid_stats["mean_c"], resid_stats["std_c"])
        alarms = [
            det.update(float(raw_arr[lookback + i, 0]), float(y_pred_c[i, 0])).alarm
            for i in range(n_win)
        ]
        far = float(np.mean(alarms))
        return rmse_1, rmse_10, far

    clean_m, noisy_m, cond_m = [], [], []
    for rid in test_runs:
        sub = df[df["simulationRun"] == rid][list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        noisy = inject_esp32_hardware_noise(sub, rng)

        conditioner = SensorConditioner()
        conditioned = np.zeros_like(noisy)
        for i in range(len(noisy)):
            row_dict = {col: float(noisy[i, j]) for j, col in enumerate(FEATURE_COLUMNS)}
            c_row, _ = conditioner.process_row(row_dict, now_ts=float(i))
            conditioned[i] = [c_row[col] for col in FEATURE_COLUMNS]

        clean_m.append(eval_stream(sub, sub))
        noisy_m.append(eval_stream(noisy, sub))
        cond_m.append(eval_stream(conditioned, sub))

    def agg(vals: list[tuple[float, float, float]]) -> dict[str, float]:
        arr = np.asarray(vals)
        return {
            "t+1_rmse_c": round(float(np.mean(arr[:, 0])), 5),
            "t+10_rmse_c": round(float(np.mean(arr[:, 1])), 5),
            "false_alarm_rate": round(float(np.mean(arr[:, 2])), 4),
        }

    report = {
        "empirical_esp32_db": empirical_db,
        "runs_evaluated": len(test_runs),
        "noise_profile": {
            "pt100_max31865": "sigma=0.12 C + 0.03125 C 15-bit quantization",
            "ads1115_pressure": "sigma=3.5 kPa supply/EMI ripple",
            "jsn_sr04t_level": "sigma=0.8 cm + 3% multipath spikes + 12% 0.0 echo dropouts",
            "yf_b10_s_flow": "sigma=0.45 L/min pulse quantization",
        },
        "results": {
            "clean_tep": agg(clean_m),
            "raw_noisy_esp32": agg(noisy_m),
            "conditioned_kalman_mad": agg(cond_m),
        },
    }

    out_path = artifacts_dir / "noise_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== ESP32 Hardware Noise & Signal Conditioning Benchmark (20 Held-Out Runs) ===", flush=True)
    print(f"{'Stream':26s} | {'t+1 RMSE (C)':>13s} | {'t+10 RMSE (C)':>14s} | {'False Alarm Rate':>16s}", flush=True)
    print("-" * 78, flush=True)
    for k, v in report["results"].items():
        print(
            f"{k:26s} | {v['t+1_rmse_c']:13.5f} | {v['t+10_rmse_c']:14.5f} | {v['false_alarm_rate']*100:15.2f}%",
            flush=True,
        )
    print(f"\nSaved noise benchmark report -> {out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ESP32 Hardware Noise & Signal Conditioning Benchmark.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_TEP_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--n-runs", type=int, default=20)
    args = parser.parse_args()
    run_esp32_noise_benchmark(args.csv, args.artifacts_dir, n_runs=args.n_runs)


if __name__ == "__main__":
    main()
