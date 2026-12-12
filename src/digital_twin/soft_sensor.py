"""Physics-Informed Soft-Sensor & Axial Profile Observer for Columna 4.

Takes ONLY low-cost ESP32-measurable channels (PT100 temperatures, ADS1115 pressure,
JSN-SR04T tank level, YF-B10-S feed flow, hot-oil duty, reflux ratio) and infers
unmeasured internal column states:
  1. Distillate purity x_D (wt% MeOH) with calibrated [q10, q50, q90] 80% CQR intervals
  2. Bottoms solvent loss x_B (wt% MeOH) with calibrated [q10, q50, q90] 80% CQR intervals
  3. Full 10-zone axial column temperature profile T(z_1..z_10) along the 55 ft tower

Enforces differentiable MESH thermodynamic constraints inside the PyTorch loss:
  - Antoine + Margules Vapor-Liquid Equilibrium (VLE) bubble-point consistency at dome & bottoms
  - Axial temperature monotonicity T(z_k) <= T(z_{k+1})
  - Separation ordering x_B <= x_D
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from digital_twin.columna4_mesh import (
    ANTOINE_MMHG,
    MARGULES_A_MEOH_WATER,
    MOLAR_MASS_G_MOL,
    Columna4Spec,
)
from digital_twin.config import DEFAULT_ARTIFACTS_DIR
from digital_twin.data import scaler_from_dict, scaler_to_dict

ESP32_INPUT_COLS: tuple[str, ...] = (
    "T_top_c",
    "T_bottom_c",
    "pressure_psig",
    "tank_level_pct",
    "feed_flow_lpm",
    "reboiler_duty_kw",
    "reflux_ratio",
)
AXIAL_TEMP_COLS: tuple[str, ...] = tuple(f"T_zone_{i:02d}" for i in range(1, 11))


class Columna4SoftSensorNet(nn.Module):
    """Multi-task GRU Soft-Sensor predicting (x_D quantiles, x_B quantiles, 10-zone T profile)."""

    def __init__(
        self,
        n_inputs: int = len(ESP32_INPUT_COLS),
        hidden_size: int = 64,
        num_layers: int = 2,
        n_zones: int = 10,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_inputs,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
        )
        # Purity heads: [raw_lo_delta, logit_q50, raw_hi_delta] for x_D and x_B
        self.xd_head = nn.Linear(hidden_size, 3)
        self.xb_head = nn.Linear(hidden_size, 3)
        # 10-zone axial temperature profile head (in scaled degC)
        self.profile_head = nn.Linear(hidden_size, n_zones)

    def forward(self, x_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        out, _ = self.gru(x_seq)
        h = self.shared(out[:, -1, :])

        def decode_purity(raw: torch.Tensor) -> torch.Tensor:
            q50 = torch.sigmoid(raw[:, 1])
            lo_d = F.softplus(raw[:, 0]) * 0.15 + 1e-4
            hi_d = F.softplus(raw[:, 2]) * 0.15 + 1e-4
            q10 = torch.clamp(q50 - lo_d, 0.0, 1.0)
            q90 = torch.clamp(q50 + hi_d, 0.0, 1.0)
            return torch.stack([q10, q50, q90], dim=-1)

        return {
            "x_D": decode_purity(self.xd_head(h)),       # (B, 3) wt frac [q10, q50, q90]
            "x_B": decode_purity(self.xb_head(h)),       # (B, 3) wt frac [q10, q50, q90]
            "T_profile_scaled": self.profile_head(h),    # (B, 10) scaled axial temps
        }


def _psat_bar_torch(comp: str, temp_c: torch.Tensor) -> torch.Tensor:
    a, b, c = ANTOINE_MMHG[comp]
    p_mmhg = torch.pow(10.0, a - b / (temp_c + c))
    return p_mmhg / 750.061683


def _mass_to_mol_meoh_torch(w_meoh: torch.Tensor) -> torch.Tensor:
    mw_m = MOLAR_MASS_G_MOL["methanol"]
    mw_w = MOLAR_MASS_G_MOL["water"]
    n_m = w_meoh / mw_m
    n_w = (1.0 - w_meoh) / mw_w
    return torch.clamp(n_m / (n_m + n_w + 1e-8), 1e-6, 1.0 - 1e-6)


def compute_mesh_vle_loss(
    preds: dict[str, torch.Tensor],
    x_seq_scaled: torch.Tensor,
    x_scaler: StandardScaler,
    t_scaler: StandardScaler,
    spec: Columna4Spec,
) -> dict[str, torch.Tensor]:
    """Differentiable MESH thermodynamic residuals for Methanol-Water Columna 4.

    1. VLE bubble-point consistency at dome (T_top, P_top) for predicted x_D
    2. VLE bubble-point consistency at bottoms (T_bottom, P_bottom) for predicted x_B
    3. Axial temperature monotonicity along the 10 packed zones
    4. Separation ordering x_B <= x_D
    """
    device = x_seq_scaled.device
    dtype = x_seq_scaled.dtype

    x_scale = torch.as_tensor(x_scaler.scale_, device=device, dtype=dtype)
    x_mean = torch.as_tensor(x_scaler.mean_, device=device, dtype=dtype)
    last_phys = x_seq_scaled[:, -1, :] * x_scale + x_mean

    t_top = torch.clamp(last_phys[:, 0], 40.0, 130.0)
    t_bot = torch.clamp(last_phys[:, 1], 40.0, 135.0)
    p_psig = last_phys[:, 2]
    p_top_bar = spec.ambient_bar + p_psig * 0.0689476
    p_bot_bar = p_top_bar + spec.dp_column_bar

    def vle_residual(w_meoh: torch.Tensor, t_c: torch.Tensor, p_bar: torch.Tensor) -> torch.Tensor:
        xm = _mass_to_mol_meoh_torch(w_meoh)
        xw = 1.0 - xm
        gm = torch.exp(MARGULES_A_MEOH_WATER * (xw ** 2))
        gw = torch.exp(MARGULES_A_MEOH_WATER * (xm ** 2))
        p_calc = xm * gm * _psat_bar_torch("methanol", t_c) + xw * gw * _psat_bar_torch("water", t_c)
        return torch.mean(((p_calc - p_bar) / p_bar) ** 2)

    xd_med = preds["x_D"][:, 1]
    xb_med = preds["x_B"][:, 1]
    vle_top = vle_residual(xd_med, t_top, p_top_bar)
    vle_bot = vle_residual(xb_med, t_bot, p_bot_bar)

    # Axial temperature monotonicity in physical degC
    t_scale = torch.as_tensor(t_scaler.scale_, device=device, dtype=dtype)
    t_mean = torch.as_tensor(t_scaler.mean_, device=device, dtype=dtype)
    t_prof_c = preds["T_profile_scaled"] * t_scale + t_mean
    mono_loss = torch.mean(F.relu(t_prof_c[:, :-1] - t_prof_c[:, 1:]) ** 2)

    # Separation ordering x_B <= x_D
    order_loss = torch.mean(F.relu(xb_med - xd_med) ** 2)

    return {
        "vle": vle_top + vle_bot,
        "mono": mono_loss,
        "order": order_loss,
    }


def _quantile_loss_1d(pred_q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    q = torch.tensor([0.10, 0.50, 0.90], device=pred_q.device, dtype=pred_q.dtype).view(1, 3)
    diff = target.unsqueeze(-1) - pred_q
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def build_soft_sensor_windows(
    df: pd.DataFrame,
    x_scaler: StandardScaler,
    t_scaler: StandardScaler,
    lookback: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, xds, xbs, tps = [], [], [], []
    for _, run_df in df.groupby("run_id", sort=False):
        x_sc = x_scaler.transform(run_df[list(ESP32_INPUT_COLS)].to_numpy(dtype=np.float32)).astype(np.float32)
        t_sc = t_scaler.transform(run_df[list(AXIAL_TEMP_COLS)].to_numpy(dtype=np.float32)).astype(np.float32)
        xd = run_df["x_D_wt"].to_numpy(dtype=np.float32)
        xb = run_df["x_B_wt"].to_numpy(dtype=np.float32)
        n = len(run_df)
        if n <= lookback:
            continue
        idx = np.arange(lookback)[None, :] + np.arange(n - lookback + 1)[:, None]
        end_idx = np.arange(lookback - 1, n)
        xs.append(x_sc[idx])
        xds.append(xd[end_idx])
        xbs.append(xb[end_idx])
        tps.append(t_sc[end_idx])
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(xds, axis=0),
        np.concatenate(xbs, axis=0),
        np.concatenate(tps, axis=0),
    )


def evaluate_soft_sensor(
    model: Columna4SoftSensorNet,
    X: np.ndarray,
    y_xd: np.ndarray,
    y_xb: np.ndarray,
    y_tp_scaled: np.ndarray,
    t_scaler: StandardScaler,
    device: torch.device,
    cqr_xd: float = 0.0,
    cqr_xb: float = 0.0,
) -> dict[str, float]:
    model.eval()
    p_xd, p_xb, p_tp = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out = model(torch.from_numpy(X[i : i + 512]).to(device))
            p_xd.append(out["x_D"].cpu().numpy())
            p_xb.append(out["x_B"].cpu().numpy())
            p_tp.append(out["T_profile_scaled"].cpu().numpy())

    xd_q = np.concatenate(p_xd, axis=0)
    xb_q = np.concatenate(p_xb, axis=0)
    tp_c = t_scaler.inverse_transform(np.concatenate(p_tp, axis=0))
    yt_c = t_scaler.inverse_transform(y_tp_scaled)

    cov_xd = float(np.mean((y_xd >= xd_q[:, 0] - cqr_xd) & (y_xd <= xd_q[:, 2] + cqr_xd)))
    cov_xb = float(np.mean((y_xb >= xb_q[:, 0] - cqr_xb) & (y_xb <= xb_q[:, 2] + cqr_xb)))

    return {
        "x_D_mae_wt_pct": round(float(mean_absolute_error(y_xd, xd_q[:, 1]) * 100.0), 4),
        "x_D_rmse_wt_pct": round(float(np.sqrt(mean_squared_error(y_xd, xd_q[:, 1])) * 100.0), 4),
        "x_D_cov80": round(cov_xd, 4),
        "x_B_mae_wt_pct": round(float(mean_absolute_error(y_xb, xb_q[:, 1]) * 100.0), 4),
        "x_B_rmse_wt_pct": round(float(np.sqrt(mean_squared_error(y_xb, xb_q[:, 1])) * 100.0), 4),
        "x_B_cov80": round(cov_xb, 4),
        "axial_T_rmse_c": round(float(np.sqrt(mean_squared_error(yt_c.ravel(), tp_c.ravel()))), 4),
    }


def train_and_ablate_soft_sensor(
    nom_csv: Path,
    ood_csv: Path,
    fouled_csv: Path,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    lookback: int = 15,
    epochs: int = 35,
    seed: int = 7,
) -> dict[str, Any]:
    """Train Black-Box GRU vs. MESH-PINN Soft-Sensor and ablate on Nominal, OOD, and Fouled regimes."""
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = Columna4Spec(system="methanol_water")

    nom_df = pd.read_csv(nom_csv)
    ood_df = pd.read_csv(ood_csv)
    fouled_df = pd.read_csv(fouled_csv)

    runs = nom_df["run_id"].drop_duplicates().to_numpy()
    n_tr = int(len(runs) * 0.70)
    n_va = int(len(runs) * 0.15)
    tr_df = nom_df[nom_df["run_id"].isin(runs[:n_tr])]
    va_df = nom_df[nom_df["run_id"].isin(runs[n_tr : n_tr + n_va])]
    te_df = nom_df[nom_df["run_id"].isin(runs[n_tr + n_va :])]

    x_scaler = StandardScaler().fit(tr_df[list(ESP32_INPUT_COLS)].to_numpy(dtype=np.float32))
    t_scaler = StandardScaler().fit(tr_df[list(AXIAL_TEMP_COLS)].to_numpy(dtype=np.float32))

    X_tr, xd_tr, xb_tr, tp_tr = build_soft_sensor_windows(tr_df, x_scaler, t_scaler, lookback)
    X_va, xd_va, xb_va, tp_va = build_soft_sensor_windows(va_df, x_scaler, t_scaler, lookback)
    X_te, xd_te, xb_te, tp_te = build_soft_sensor_windows(te_df, x_scaler, t_scaler, lookback)
    X_ood, xd_ood, xb_ood, tp_ood = build_soft_sensor_windows(ood_df, x_scaler, t_scaler, lookback)
    X_fl, xd_fl, xb_fl, tp_fl = build_soft_sensor_windows(fouled_df, x_scaler, t_scaler, lookback)

    def fit_one(use_physics: bool) -> tuple[Columna4SoftSensorNet, float, float]:
        torch.manual_seed(seed)
        net = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_tr),
                torch.from_numpy(xd_tr),
                torch.from_numpy(xb_tr),
                torch.from_numpy(tp_tr),
            ),
            batch_size=256,
            shuffle=True,
        )
        best_val = float("inf")
        best_state = None
        tag = "MESH-PINN" if use_physics else "BlackBox-GRU"

        for ep in range(1, epochs + 1):
            net.train()
            for xb_seq, y_xd, y_xb, y_tp in loader:
                xb_seq = xb_seq.to(device)
                y_xd, y_xb, y_tp = y_xd.to(device), y_xb.to(device), y_tp.to(device)
                opt.zero_grad()
                out = net(xb_seq)
                data_loss = (
                    4.0 * _quantile_loss_1d(out["x_D"], y_xd)
                    + 6.0 * _quantile_loss_1d(out["x_B"], y_xb)
                    + 0.20 * F.mse_loss(out["T_profile_scaled"], y_tp)
                )
                if use_physics:
                    phys = compute_mesh_vle_loss(out, xb_seq, x_scaler, t_scaler, spec)
                    loss = data_loss + 0.35 * phys["vle"] + 0.05 * phys["mono"] + 1.0 * phys["order"]
                else:
                    loss = data_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                v_out = net(torch.from_numpy(X_va).to(device))
                v_loss = float(
                    4.0 * _quantile_loss_1d(v_out["x_D"], torch.from_numpy(xd_va).to(device))
                    + 6.0 * _quantile_loss_1d(v_out["x_B"], torch.from_numpy(xb_va).to(device))
                )
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(f"[{tag:12s}] Epoch {ep:02d}/{epochs:02d} | val_purity_pinball={v_loss:.5f}", flush=True)

        if best_state is not None:
            net.load_state_dict(best_state)

        # Split-conformal 80% calibration on validation runs
        net.eval()
        with torch.no_grad():
            v_out = net(torch.from_numpy(X_va).to(device))
            v_xd = v_out["x_D"].cpu().numpy()
            v_xb = v_out["x_B"].cpu().numpy()
        n = len(xd_va)
        lvl = min(1.0, 0.80 * (1.0 + 1.0 / n))
        cqr_xd = float(np.quantile(np.maximum(v_xd[:, 0] - xd_va, xd_va - v_xd[:, 2]), lvl))
        cqr_xb = float(np.quantile(np.maximum(v_xb[:, 0] - xb_va, xb_va - v_xb[:, 2]), lvl))
        return net, cqr_xd, cqr_xb

    bb_net, bb_cqr_xd, bb_cqr_xb = fit_one(use_physics=False)
    pinn_net, pinn_cqr_xd, pinn_cqr_xb = fit_one(use_physics=True)

    report = {
        "system": "Columna 4 Methanol-Water (Columna 4.pdf design basis)",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "lookback_minutes": lookback,
        "inputs": list(ESP32_INPUT_COLS),
        "scalers": {
            "x": scaler_to_dict(x_scaler),
            "t_profile": scaler_to_dict(t_scaler),
        },
        "cqr_offsets_wt_frac": {
            "pinn_x_D": round(pinn_cqr_xd, 6),
            "pinn_x_B": round(pinn_cqr_xb, 6),
        },
        "ablation": {
            "blackbox_gru": {
                "nominal_test": evaluate_soft_sensor(bb_net, X_te, xd_te, xb_te, tp_te, t_scaler, device, bb_cqr_xd, bb_cqr_xb),
                "ood_disturbance": evaluate_soft_sensor(bb_net, X_ood, xd_ood, xb_ood, tp_ood, t_scaler, device, bb_cqr_xd, bb_cqr_xb),
                "fouled_plant_zeroshot": evaluate_soft_sensor(bb_net, X_fl, xd_fl, xb_fl, tp_fl, t_scaler, device, bb_cqr_xd, bb_cqr_xb),
            },
            "mesh_pinn_soft_sensor": {
                "nominal_test": evaluate_soft_sensor(pinn_net, X_te, xd_te, xb_te, tp_te, t_scaler, device, pinn_cqr_xd, pinn_cqr_xb),
                "ood_disturbance": evaluate_soft_sensor(pinn_net, X_ood, xd_ood, xb_ood, tp_ood, t_scaler, device, pinn_cqr_xd, pinn_cqr_xb),
                "fouled_plant_zeroshot": evaluate_soft_sensor(pinn_net, X_fl, xd_fl, xb_fl, tp_fl, t_scaler, device, pinn_cqr_xd, pinn_cqr_xb),
            },
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(pinn_net.state_dict(), artifacts_dir / "columna4_pinn_soft_sensor.pt")
    torch.save(bb_net.state_dict(), artifacts_dir / "columna4_bb_soft_sensor.pt")
    (artifacts_dir / "columna4_soft_sensor.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Columna 4 Soft-Sensor Ablation (Unmeasured Purity x_D / x_B from ESP32 Sensors Only) ===", flush=True)
    for regime in ("nominal_test", "ood_disturbance", "fouled_plant_zeroshot"):
        bb = report["ablation"]["blackbox_gru"][regime]
        pn = report["ablation"]["mesh_pinn_soft_sensor"][regime]
        print(
            f"  {regime:22s} | BlackBox: x_D={bb['x_D_mae_wt_pct']:.3f} wt%, x_B={bb['x_B_mae_wt_pct']:.3f} wt%, T(z)={bb['axial_T_rmse_c']:.3f} C"
            f" || MESH-PINN: x_D={pn['x_D_mae_wt_pct']:.3f} wt%, x_B={pn['x_B_mae_wt_pct']:.3f} wt%, T(z)={pn['axial_T_rmse_c']:.3f} C",
            flush=True,
        )
    return report
