"""Sim-to-Real Day-1 Commissioning & Few-Shot Transfer Learning Pipeline for Columna 4.

Demonstrates what happens the day Columna 4 reopens and ESP32 sensors go live:
- Takes a mismatched "real plant" dataset (18% packing fouling, 28 kW ambient heat loss,
  increased column delta-P, AND realistic ESP32 sensor noise + JSN-SR04T ultrasonic dropouts
  cleaned by Kalman+MAD signal conditioning).
- Compares 3 strategies on held-out real-plant shifts:
    1. Zero-Shot MESH-PINN (no plant data yet)
    2. From-Scratch GRU trained only on 3 hours of sparse noisy real-plant data
    3. Sim-to-Real Adapted MESH-PINN (MESH-pretrained + few-shot VLE-regularized fine-tuning)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from digital_twin.columna4_mesh import Columna4Spec
from digital_twin.config import DEFAULT_ARTIFACTS_DIR
from digital_twin.data import scaler_from_dict
from digital_twin.signal_processing import ChannelProfile, ScalarKalmanFilter
from digital_twin.soft_sensor import (
    AXIAL_TEMP_COLS,
    ESP32_INPUT_COLS,
    Columna4SoftSensorNet,
    _quantile_loss_1d,
    build_soft_sensor_windows,
    compute_mesh_vle_loss,
    evaluate_soft_sensor,
)


def corrupt_and_condition_columna4_esp32(df: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Inject realistic Columna 4 ESP32 hardware noise and pass through Kalman+MAD conditioning."""
    rng = np.random.default_rng(seed)
    out_frames: list[pd.DataFrame] = []

    profiles = {
        "T_top_c": ChannelProfile("T_top_c", 20.0, 140.0, 2.5, kalman_q=0.05, kalman_r=0.08),
        "T_bottom_c": ChannelProfile("T_bottom_c", 20.0, 150.0, 2.5, kalman_q=0.05, kalman_r=0.08),
        "pressure_psig": ChannelProfile("pressure_psig", 0.0, 20.0, 0.4, kalman_q=0.005, kalman_r=0.015),
        "tank_level_pct": ChannelProfile(
            "tank_level_pct", 1.0, 100.0, 5.0, kalman_q=0.25, kalman_r=1.5, reject_zero_dropout=True
        ),
        "feed_flow_lpm": ChannelProfile("feed_flow_lpm", 0.0, 100.0, 4.0, kalman_q=0.15, kalman_r=0.45),
    }

    for _, run_df in df.groupby("run_id", sort=False):
        sub = run_df.copy().reset_index(drop=True)
        n = len(sub)

        # Datasheet + empirical ESP32 noise (PT100, ADS1115, JSN-SR04T, YF-B10-S)
        sub["T_top_c"] += rng.normal(0.0, 0.15, size=n)
        sub["T_bottom_c"] += rng.normal(0.0, 0.15, size=n)
        sub["pressure_psig"] = np.maximum(0.1, sub["pressure_psig"] + rng.normal(0.0, 0.04, size=n))
        sub["feed_flow_lpm"] = np.maximum(0.0, sub["feed_flow_lpm"] + rng.normal(0.0, 0.40, size=n))

        lvl = sub["tank_level_pct"].to_numpy(dtype=np.float64) + rng.normal(0.0, 0.8, size=n)
        spikes = rng.random(n) < 0.03
        lvl[spikes] += rng.choice([-18.0, 20.0], size=int(np.sum(spikes)))
        dropouts = rng.random(n) < 0.12
        lvl[dropouts] = 0.0
        sub["tank_level_pct"] = lvl

        # Pass through Kalman+MAD conditioning
        for col, prof in profiles.items():
            filt = ScalarKalmanFilter(prof)
            cleaned = [filt.update(float(v), now_ts=float(i))[0] for i, v in enumerate(sub[col])]
            sub[col] = cleaned

        out_frames.append(sub)

    return pd.concat(out_frames, ignore_index=True)


def run_sim_to_real_commissioning_benchmark(
    fouled_csv: Path,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    adapt_hours: float = 3.0,
    seed: int = 7,
) -> dict[str, Any]:
    """Benchmark Day-1 Sim-to-Real adaptation on fouled real-plant shifts with ESP32 noise."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_path = artifacts_dir / "columna4_soft_sensor.json"
    weights_path = artifacts_dir / "columna4_pinn_soft_sensor.pt"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    lookback = int(meta["lookback_minutes"])
    x_scaler = scaler_from_dict(meta["scalers"]["x"])
    t_scaler = scaler_from_dict(meta["scalers"]["t_profile"])
    cqr_xd = float(meta["cqr_offsets_wt_frac"]["pinn_x_D"])
    cqr_xb = float(meta["cqr_offsets_wt_frac"]["pinn_x_B"])
    spec = Columna4Spec(system="methanol_water")

    fouled_raw = pd.read_csv(fouled_csv)
    fouled_esp32 = corrupt_and_condition_columna4_esp32(fouled_raw, seed=seed + 55)

    run_ids = fouled_esp32["run_id"].drop_duplicates().to_list()
    # Use just the first `adapt_hours` (180 samples) of run 0 as Day-1 commissioning shift
    adapt_samples = int(adapt_hours * 60)
    adapt_df = fouled_esp32[fouled_esp32["run_id"] == run_ids[0]].iloc[:adapt_samples].copy()
    test_df = fouled_esp32[fouled_esp32["run_id"].isin(run_ids[1:])].copy()

    X_ad, xd_ad, xb_ad, tp_ad = build_soft_sensor_windows(adapt_df, x_scaler, t_scaler, lookback)
    X_te, xd_te, xb_te, tp_te = build_soft_sensor_windows(test_df, x_scaler, t_scaler, lookback)

    # 1. Zero-shot MESH-PINN
    zeroshot = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(device)
    zeroshot.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    m_zeroshot = evaluate_soft_sensor(zeroshot, X_te, xd_te, xb_te, tp_te, t_scaler, device, cqr_xd, cqr_xb)

    # 2. From-scratch GRU trained ONLY on the 3-hour Day-1 commissioning log
    def train_small(net: Columna4SoftSensorNet, lr: float, epochs: int, use_vle: bool) -> Columna4SoftSensorNet:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_ad),
                torch.from_numpy(xd_ad),
                torch.from_numpy(xb_ad),
                torch.from_numpy(tp_ad),
            ),
            batch_size=32,
            shuffle=True,
        )
        for _ in range(epochs):
            net.train()
            for xb_seq, y_xd, y_xb, y_tp in loader:
                xb_seq = xb_seq.to(device)
                y_xd, y_xb, y_tp = y_xd.to(device), y_xb.to(device), y_tp.to(device)
                opt.zero_grad()
                out = net(xb_seq)
                loss = (
                    4.0 * _quantile_loss_1d(out["x_D"], y_xd)
                    + 6.0 * _quantile_loss_1d(out["x_B"], y_xb)
                    + 0.20 * F.mse_loss(out["T_profile_scaled"], y_tp)
                )
                if use_vle:
                    phys = compute_mesh_vle_loss(out, xb_seq, x_scaler, t_scaler, spec)
                    loss = loss + 0.25 * phys["vle"] + 0.05 * phys["mono"] + 1.0 * phys["order"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        return net

    torch.manual_seed(seed)
    scratch = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(device)
    scratch = train_small(scratch, lr=2e-3, epochs=45, use_vle=False)
    m_scratch = evaluate_soft_sensor(scratch, X_te, xd_te, xb_te, tp_te, t_scaler, device)

    # 3. Sim-to-Real Adapted MESH-PINN (pretrained weights + gentle few-shot VLE-regularized adaptation)
    adapted = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(device)
    adapted.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    adapted = train_small(adapted, lr=5e-4, epochs=30, use_vle=True)
    m_adapted = evaluate_soft_sensor(adapted, X_te, xd_te, xb_te, tp_te, t_scaler, device, cqr_xd, cqr_xb)

    torch.save(adapted.state_dict(), artifacts_dir / "columna4_adapted_soft_sensor.pt")

    report = {
        "scenario": "Fouled Real Plant (18% packing fouling, 28 kW heat loss, ESP32 noise + JSN-SR04T dropouts)",
        "commissioning_data": f"{adapt_hours:.1f} hours ({len(X_ad)} windows) from shift 1; evaluated on {len(run_ids) - 1} unseen shifts ({len(X_te)} windows)",
        "results": {
            "zeroshot_mesh_pinn": m_zeroshot,
            "from_scratch_3h_only": m_scratch,
            "sim2real_adapted_mesh_pinn": m_adapted,
        },
    }
    out_path = artifacts_dir / "commissioning_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Day-1 Sim-to-Real Commissioning Benchmark (Fouled Plant + Noisy ESP32) ===", flush=True)
    print(f"{'Strategy':28s} | {'x_D MAE (wt%)':>13s} | {'x_B MAE (wt%)':>13s} | {'Axial T RMSE (C)':>16s}", flush=True)
    print("-" * 80, flush=True)
    for k, v in report["results"].items():
        print(
            f"{k:28s} | {v['x_D_mae_wt_pct']:13.4f} | {v['x_B_mae_wt_pct']:13.4f} | {v['axial_T_rmse_c']:16.4f}",
            flush=True,
        )
    print(f"\nSaved commissioning report -> {out_path}", flush=True)
    return report
