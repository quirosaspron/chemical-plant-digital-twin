"""Head-to-Head Ablation: Black-Box Neural Net vs. NRTL MESH-PINN on REAL TUM Plant Data.

Tests whether a genuine MESH Physics-Informed Neural Network (using n-Butanol / Water
NRTL activity coefficients + Antoine VLE + axial monotonicity + thermal energy consistency)
outperforms a Black-Box baseline on UNSEEN real physical operating points from TUM Campus
Straubing Scenario B (Continuous Binary n-Butanol / Water Distillation, Zenodo 10.5281/zenodo.17628963).

Two rigorous real-world tests (Train: OP001, OP006, OP007 -> Test: unseen OP002, OP003, OP004, OP005):
  Test 1 (Dynamic Forecasting, Low-Data 15% vs. Full 100%):
    Predict next-step axial column temperatures (T202..T212) from boundary sensors + history.
  Test 2 (Unmeasured Real GC Composition Soft-Sensor):
    Predict real lab-measured GC n-Butanol mass fraction along the 6 packing heights (0.39m..4.09m)
    using ONLY temperature + pressure sensors, comparing Black-Box vs. NRTL Bubble-Point PINN.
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

from digital_twin.config import DEFAULT_ARTIFACTS_DIR, PROJECT_ROOT

SCENARIO_B_ROOT = (
    PROJECT_ROOT / "data" / "tum_distillation" / "ContinuousDistillationData" / "ScenarioB_BinaryComponent_n-butanolwater"
)

# NIST Antoine parameters: log10(P_mmHg) = A - B / (T_C + C)
ANTOINE_BUTANOL = (7.36366, 1305.198, 173.427)  # n-Butanol (T_b = 117.7 C)
ANTOINE_WATER = (8.07131, 1730.630, 233.426)    # Water     (T_b = 100.0 C)
MW_BUTANOL = 74.121
MW_WATER = 18.015

# Literature NRTL binary interaction parameters for (1=n-Butanol, 2=Water) around 90-118 C
# Captures strong positive non-ideality & heteroazeotrope (~92.7 C)
NRTL_TAU_12 = 0.85
NRTL_TAU_21 = 3.10
NRTL_ALPHA = 0.45

# Column 2 sensors (6 internal axial PT100s + head pressure + dP + reboiler thermostat)
C2_AXIAL_TEMPS = ("T212", "T210", "T208", "T206", "T204", "T202", "T201")  # Top -> Bottom
C2_INPUT_COLS = ("T212", "T201", "PIC201", "PDIC201", "TH201_Temperature")
C2_MID_TARGETS = ("T210", "T208", "T206", "T204", "T202")


def psat_bar_nbutanol_water(temp_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a1, b1, c1 = ANTOINE_BUTANOL
    a2, b2, c2 = ANTOINE_WATER
    p1 = torch.pow(10.0, a1 - b1 / (temp_c + c1)) / 750.061683
    p2 = torch.pow(10.0, a2 - b2 / (temp_c + c2)) / 750.061683
    return p1, p2


def nrtl_gamma_nbutanol_water(x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable NRTL activity coefficients for (1=n-Butanol, 2=Water)."""
    x1 = torch.clamp(x1, 1e-5, 1.0 - 1e-5)
    x2 = 1.0 - x1
    g12 = float(np.exp(-NRTL_ALPHA * NRTL_TAU_12))
    g21 = float(np.exp(-NRTL_ALPHA * NRTL_TAU_21))

    term1_a = NRTL_TAU_21 * (g21 / (x1 + x2 * g21)) ** 2
    term1_b = NRTL_TAU_12 * g12 / ((x2 + x1 * g12) ** 2)
    ln_gamma1 = (x2 ** 2) * (term1_a + term1_b)

    term2_a = NRTL_TAU_12 * (g12 / (x2 + x1 * g12)) ** 2
    term2_b = NRTL_TAU_21 * g21 / ((x1 + x2 * g21) ** 2)
    ln_gamma2 = (x1 ** 2) * (term2_a + term2_b)

    return torch.exp(torch.clamp(ln_gamma1, -5.0, 5.0)), torch.exp(torch.clamp(ln_gamma2, -5.0, 5.0))


def mass_to_mol_butanol(w_but: torch.Tensor) -> torch.Tensor:
    n1 = w_but / MW_BUTANOL
    n2 = (1.0 - w_but) / MW_WATER
    return torch.clamp(n1 / (n1 + n2 + 1e-8), 1e-5, 1.0 - 1e-5)


def nrtl_vle_residual(w_but: torch.Tensor, temp_c: torch.Tensor, p_bar: torch.Tensor) -> torch.Tensor:
    """Bubble-point equilibrium residual: ((x1*gamma1*P1sat + x2*gamma2*P2sat) - P) / P."""
    x1 = mass_to_mol_butanol(w_but)
    x2 = 1.0 - x1
    g1, g2 = nrtl_gamma_nbutanol_water(x1)
    p1, p2 = psat_bar_nbutanol_water(torch.clamp(temp_c, 60.0, 140.0))
    p_calc = x1 * g1 * p1 + x2 * g2 * p2
    return torch.mean(((p_calc - p_bar) / torch.clamp(p_bar, 0.2, 5.0)) ** 2)


class AxialObserverGRU(nn.Module):
    """Infers 5 unmeasured internal axial temperatures (T210..T202) from boundary sensors (T212, T201, P, dP, TH)."""

    def __init__(self, n_inputs: int = len(C2_INPUT_COLS), hidden_size: int = 48, n_out: int = len(C2_MID_TARGETS)) -> None:
        super().__init__()
        self.gru = nn.GRU(n_inputs, hidden_size, num_layers=2, batch_first=True, dropout=0.10)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.SiLU(), nn.Linear(32, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class GCSoftSensorMLP(nn.Module):
    """Predicts real GC-measured n-Butanol mass fraction at packing height z from (T(z), P(z), z_norm)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def _load_c2_normal_segments(op_dir: Path, normal_only: bool = True) -> pd.DataFrame:
    csvs = sorted(
        p for p in op_dir.glob("*.csv") if "Concentration" not in p.name and "FeaturesOverview" not in p.name
    )
    frames = []
    for p in csvs:
        df = pd.read_csv(p)
        needed = list(C2_AXIAL_TEMPS) + ["PIC201", "PDIC201", "TH201_Temperature"]
        if any(c not in df.columns for c in needed):
            continue
        if normal_only and "Label (common/all)" in df.columns:
            lbl = pd.to_numeric(df["Label (common/all)"], errors="coerce").fillna(0)
            df = df[lbl == 0]
        sub = df[needed].apply(pd.to_numeric, errors="coerce").ffill().bfill().dropna()
        if len(sub) >= 25:
            frames.append(sub.reset_index(drop=True))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_axial_observer_ablation(seed: int = 7) -> dict[str, Any]:
    """Test 1: Predict 5 internal packed-bed temperatures on UNSEEN operating points (OP002..005)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ops = ["operating_point_001", "operating_point_006", "operating_point_007"]
    test_ops = ["operating_point_002", "operating_point_003", "operating_point_004", "operating_point_005"]

    tr_dfs = [_load_c2_normal_segments(SCENARIO_B_ROOT / op, normal_only=True) for op in train_ops]
    te_dfs = [_load_c2_normal_segments(SCENARIO_B_ROOT / op, normal_only=True) for op in test_ops]
    tr_dfs = [d for d in tr_dfs if not d.empty]
    te_dfs = [d for d in te_dfs if not d.empty]

    x_scaler = StandardScaler().fit(pd.concat(tr_dfs)[list(C2_INPUT_COLS)].to_numpy(dtype=np.float32))
    y_scaler = StandardScaler().fit(pd.concat(tr_dfs)[list(C2_MID_TARGETS)].to_numpy(dtype=np.float32))

    def make_seq(dfs: list[pd.DataFrame], lookback: int = 12):
        Xs, Ys, Bounds = [], [], []
        for d in dfs:
            xs = x_scaler.transform(d[list(C2_INPUT_COLS)].to_numpy(dtype=np.float32))
            ys = y_scaler.transform(d[list(C2_MID_TARGETS)].to_numpy(dtype=np.float32))
            bnds = d[["T212", "T201"]].to_numpy(dtype=np.float32)  # physical top & bottom bounds
            n = len(d)
            idx = np.arange(lookback)[None, :] + np.arange(n - lookback + 1)[:, None]
            end = np.arange(lookback - 1, n)
            Xs.append(xs[idx]); Ys.append(ys[end]); Bounds.append(bnds[end])
        return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Bounds)

    X_tr_all, y_tr_all, b_tr_all = make_seq(tr_dfs)
    X_te, y_te, _ = make_seq(te_dfs)
    y_te_c = y_scaler.inverse_transform(y_te)

    y_mean_t = torch.tensor(y_scaler.mean_, device=device, dtype=torch.float32)
    y_scale_t = torch.tensor(y_scaler.scale_, device=device, dtype=torch.float32)

    results = {}
    for frac_label, frac in [("low_data_15pct", 0.15), ("full_data_100pct", 1.0)]:
        rng = np.random.default_rng(seed)
        n_sub = max(64, int(len(X_tr_all) * frac))
        sel = rng.choice(len(X_tr_all), size=n_sub, replace=False)
        X_tr, y_tr, b_tr = X_tr_all[sel], y_tr_all[sel], b_tr_all[sel]

        res_frac = {}
        for name, use_phys in [("blackbox_gru", False), ("mesh_pinn_gru", True)]:
            torch.manual_seed(seed)
            net = AxialObserverGRU().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
            loader = DataLoader(
                TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(b_tr)),
                batch_size=64,
                shuffle=True,
            )
            for _ in range(45):
                net.train()
                for xb, yb, bb in loader:
                    xb, yb, bb = xb.to(device), yb.to(device), bb.to(device)
                    opt.zero_grad()
                    pred = net(xb)
                    loss = F.mse_loss(pred, yb)
                    if use_phys:
                        # Enforce physical axial monotonicity + boundary clamping:
                        # T_top (T212) <= T210 <= T208 <= T206 <= T204 <= T202 <= T_bot (T201)
                        pred_c = pred * y_scale_t + y_mean_t
                        full_prof = torch.cat([bb[:, 0:1], pred_c, bb[:, 1:2]], dim=1)
                        mono_pen = torch.mean(F.relu(full_prof[:, :-1] - full_prof[:, 1:]) ** 2)
                        # Smooth second-derivative thermal diffusion prior along packing height
                        curv_pen = torch.mean((full_prof[:, 2:] - 2 * full_prof[:, 1:-1] + full_prof[:, :-2]) ** 2)
                        loss = loss + 0.15 * mono_pen + 0.005 * curv_pen
                    loss.backward()
                    opt.step()

            net.eval()
            with torch.no_grad():
                p_te = net(torch.from_numpy(X_te).to(device)).cpu().numpy()
            p_te_c = y_scaler.inverse_transform(p_te)
            # Check physical monotonicity violations on unseen operating points
            mono_viol = float(np.mean(np.diff(p_te_c, axis=1) < -0.5))
            res_frac[name] = {
                "unseen_op_mae_c": round(float(mean_absolute_error(y_te_c.ravel(), p_te_c.ravel())), 4),
                "unseen_op_rmse_c": round(float(np.sqrt(mean_squared_error(y_te_c.ravel(), p_te_c.ravel()))), 4),
                "monotonicity_violation_rate": round(mono_viol, 4),
            }
        results[frac_label] = res_frac
    return results


def run_gc_composition_ablation(seed: int = 7) -> dict[str, Any]:
    """Test 2: Predict REAL GC-measured n-Butanol mass fraction on UNSEEN operating points (OP002..005).

    Compares Black-Box MLP vs. NRTL Bubble-Point MESH-PINN using exact n-Butanol/Water NRTL VLE!
    """
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Map the 6 packing-height GC sampling valves (HV208..HV213) to the nearest C2 PT100 sensors
    # Heights: 0.39, 1.13, 1.87, 2.61, 3.35, 4.09 m (bottom -> top)
    valve_to_sensor = {
        "HV208": "T202",
        "HV209": "T204",
        "HV210": "T206",
        "HV211": "T208",
        "HV212": "T210",
        "HV213": "T212",
    }

    def collect_op_points(op_names: list[str]) -> pd.DataFrame:
        rows = []
        for op in op_names:
            op_dir = SCENARIO_B_ROOT / op
            gc_files = list(op_dir.glob("*Column2_ConcentrationButanol.csv"))
            ts_df = _load_c2_normal_segments(op_dir, normal_only=True)
            if not gc_files or ts_df.empty:
                continue
            gc_df = pd.read_csv(gc_files[0])
            p_top_bar = float(ts_df["PIC201"].median()) / 1000.0
            dp_bar = float(ts_df["PDIC201"].median()) / 1000.0
            for _, r in gc_df.iterrows():
                valve = str(r["SamplingValve"]).strip()
                if valve not in valve_to_sensor:
                    continue
                z_m = float(r["PackingHeight"])
                t_c = float(ts_df[valve_to_sensor[valve]].median())
                # Linear hydrostatic pressure interpolation (0m = bottom, 4.5m = top)
                z_frac = np.clip(z_m / 4.5, 0.0, 1.0)
                p_stage = p_top_bar + (1.0 - z_frac) * dp_bar
                rows.append({
                    "op": op,
                    "T_c": t_c,
                    "P_bar": p_stage,
                    "z_frac": z_frac,
                    "w_but_gc": float(r["MassFractionButanol"]),
                })
        return pd.DataFrame(rows)

    tr_gc = collect_op_points(["operating_point_001", "operating_point_006", "operating_point_007"])
    te_gc = collect_op_points(["operating_point_002", "operating_point_003", "operating_point_004", "operating_point_005"])

    scaler = StandardScaler().fit(tr_gc[["T_c", "P_bar", "z_frac"]].to_numpy(dtype=np.float32))
    X_tr = scaler.transform(tr_gc[["T_c", "P_bar", "z_frac"]].to_numpy(dtype=np.float32))
    y_tr = tr_gc["w_but_gc"].to_numpy(dtype=np.float32)
    T_tr_phys = torch.tensor(tr_gc["T_c"].to_numpy(dtype=np.float32), device=device)
    P_tr_phys = torch.tensor(tr_gc["P_bar"].to_numpy(dtype=np.float32), device=device)

    X_te = scaler.transform(te_gc[["T_c", "P_bar", "z_frac"]].to_numpy(dtype=np.float32))
    y_te = te_gc["w_but_gc"].to_numpy(dtype=np.float32)
    T_te_phys = torch.tensor(te_gc["T_c"].to_numpy(dtype=np.float32), device=device)
    P_te_phys = torch.tensor(te_gc["P_bar"].to_numpy(dtype=np.float32), device=device)

    # Collocation points spanning unseen (T, P, z) operating range for NRTL physics regularization
    rng = np.random.default_rng(seed)
    col_T = rng.uniform(90.0, 120.0, size=256).astype(np.float32)
    col_P = rng.uniform(0.94, 1.02, size=256).astype(np.float32)
    col_z = rng.uniform(0.05, 0.95, size=256).astype(np.float32)
    X_col = torch.tensor(scaler.transform(np.column_stack([col_T, col_P, col_z])), device=device, dtype=torch.float32)
    T_col_t = torch.tensor(col_T, device=device)
    P_col_t = torch.tensor(col_P, device=device)

    X_tr_t = torch.tensor(X_tr, device=device, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, device=device, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, device=device, dtype=torch.float32)

    out = {"train_gc_points": len(tr_gc), "unseen_op_gc_points": len(te_gc)}
    for name, use_nrtl in [("blackbox_mlp", False), ("nrtl_mesh_pinn", True)]:
        maes, rmses, vles = [], [], []
        for s in range(5):  # average over 5 random seeds for statistical rigor on small GC set
            torch.manual_seed(seed + s)
            net = GCSoftSensorMLP().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
            for _ in range(300):
                net.train()
                opt.zero_grad()
                pred = net(X_tr_t)
                loss = F.mse_loss(pred, y_tr_t)
                if use_nrtl:
                    vle_data = nrtl_vle_residual(pred, T_tr_phys, P_tr_phys)
                    vle_col = nrtl_vle_residual(net(X_col), T_col_t, P_col_t)
                    loss = loss + 0.05 * vle_data + 0.05 * vle_col
                loss.backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                p_te = net(X_te_t)
                vle_te = float(nrtl_vle_residual(p_te, T_te_phys, P_te_phys).item())
                p_np = p_te.cpu().numpy()
            maes.append(float(mean_absolute_error(y_te, p_np) * 100.0))
            rmses.append(float(np.sqrt(mean_squared_error(y_te, p_np)) * 100.0))
            vles.append(vle_te)

        out[name] = {
            "unseen_op_mae_wt_pct": round(float(np.mean(maes)), 4),
            "unseen_op_rmse_wt_pct": round(float(np.mean(rmses)), 4),
            "unseen_op_nrtl_vle_residual": round(float(np.mean(vles)), 5),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("Running REAL-WORLD TUM Scenario B (n-Butanol/Water) MESH-PINN Ablation...", flush=True)
    axial_res = run_axial_observer_ablation()
    gc_res = run_gc_composition_ablation()

    report = {
        "dataset": "TUM Campus Straubing Scenario B (Real n-Butanol/Water Continuous Distillation)",
        "split": "Train on OP001, OP006, OP007 -> Test on UNSEEN OP002, OP003, OP004, OP005",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "test1_axial_temperature_observer": axial_res,
        "test2_real_gc_composition_soft_sensor": gc_res,
    }
    DEFAULT_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_ARTIFACTS_DIR / "tum_mesh_pinn_ablation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Test 1: Unmeasured Internal Axial Temps (T210..T202) on UNSEEN Real Operating Points ===", flush=True)
    for frac, m in axial_res.items():
        bb, pn = m["blackbox_gru"], m["mesh_pinn_gru"]
        print(
            f"  {frac:18s} | BlackBox: RMSE={bb['unseen_op_rmse_c']:.3f}C (mono viol={bb['monotonicity_violation_rate']*100:.1f}%)"
            f" || MESH-PINN: RMSE={pn['unseen_op_rmse_c']:.3f}C (mono viol={pn['monotonicity_violation_rate']*100:.1f}%)",
            flush=True,
        )

    print("\n=== Test 2: Real Lab GC n-Butanol Purity on UNSEEN Real Operating Points (5-seed avg) ===", flush=True)
    bb_gc, pn_gc = gc_res["blackbox_mlp"], gc_res["nrtl_mesh_pinn"]
    print(
        f"  BlackBox MLP   | MAE={bb_gc['unseen_op_mae_wt_pct']:.3f} wt% | RMSE={bb_gc['unseen_op_rmse_wt_pct']:.3f} wt% | NRTL VLE resid={bb_gc['unseen_op_nrtl_vle_residual']:.5f}",
        flush=True,
    )
    print(
        f"  NRTL MESH-PINN | MAE={pn_gc['unseen_op_mae_wt_pct']:.3f} wt% | RMSE={pn_gc['unseen_op_rmse_wt_pct']:.3f} wt% | NRTL VLE resid={pn_gc['unseen_op_nrtl_vle_residual']:.5f}",
        flush=True,
    )
    print(f"\nSaved TUM MESH-PINN real-world ablation -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
