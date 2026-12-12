"""Real-Plant Validation Benchmark on TUM Campus Straubing Continuous Distillation Data.

Dataset: "Time series data from a continuous distillation plant with and without anomalies
for developing machine learning anomaly detection methods" (Zenodo DOI: 10.5281/zenodo.17628963).

Key real-world industrial engineering design:
  - Operating-point-invariant representation: each experiment is centered on its local
    initial baseline (first 30 normal samples) so the model transfers cleanly across
    unseen operating points (different pressures, feed rates, and setpoints).
  - Evaluates BOTH:
      1. 10-step Head Temperature Forecasting + Split-Conformal 80% Intervals on real normal data
      2. Unsupervised Real-Plant Anomaly Detection (Multi-Channel GRU innovation + EWMA)
         trained strictly on `train_normal` runs and tested on all `test_anormal` runs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from digital_twin.config import DEFAULT_ARTIFACTS_DIR, PROJECT_ROOT

DEFAULT_TUM_ROOT = PROJECT_ROOT / "data" / "tum_distillation" / "ContinuousDistillationData"
LABEL_COL = "Label (common/all)"

SCENARIO_SENSORS: dict[str, tuple[str, ...]] = {
    "ScenarioA_SingleComponent_Water": (
        "T114", "T101", "T106", "T112", "PIC101", "PDIC101", "PDIC102", "M101", "TH101_Temperature"
    ),
    "ScenarioB_BinaryComponent_n-butanolwater": (
        "T114", "T101", "T112", "PIC101", "PDIC101", "M101", "TH101_Temperature",
        "T201", "T210", "T212", "PIC201", "PDIC201", "TH201_Temperature",
    ),
}


class OperatingPointInvariantGRU(nn.Module):
    """Multi-channel GRU predicting next-step innovation (delta) + 10-step T_head quantiles."""

    def __init__(
        self,
        n_features: int,
        horizon: int = 10,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.next_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, n_features),
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, horizon * 3),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(x)
        h = out[:, -1, :]
        # Residual skip connection from last observed timestep for sharp innovation tracking
        next_state = x[:, -1, :] + self.next_head(h)
        raw_q = self.q_head(h).view(-1, self.horizon, 3)
        q50 = x[:, -1:, 0] + raw_q[:, :, 1]
        lo = q50 - (F.softplus(raw_q[:, :, 0]) + 1e-4)
        hi = q50 + (F.softplus(raw_q[:, :, 2]) + 1e-4)
        return next_state, torch.stack([lo, q50, hi], dim=-1)


def _load_clean_run(csv_path: Path, sensors: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = [c for c in sensors if c in df.columns]
    if LABEL_COL in df.columns:
        cols.append(LABEL_COL)
    sub = df[cols].copy()
    for c in sensors:
        if c not in sub.columns:
            continue
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub[list(sensors)] = sub[list(sensors)].ffill().bfill().fillna(0.0)
    if LABEL_COL in sub.columns:
        sub[LABEL_COL] = (pd.to_numeric(sub[LABEL_COL], errors="coerce").fillna(0) != 0).astype(int)
    else:
        sub[LABEL_COL] = 0
    return sub


def _center_run(df: pd.DataFrame, sensors: tuple[str, ...], baseline_steps: int = 30) -> np.ndarray:
    """Subtract each run's initial steady baseline (operating-point invariance)."""
    raw = df[list(sensors)].to_numpy(dtype=np.float32)
    b = min(baseline_steps, max(5, len(raw) // 10))
    baseline = np.median(raw[:b], axis=0, keepdims=True)
    return raw - baseline


def _make_windows(
    arr_scaled: np.ndarray,
    labels: np.ndarray,
    lookback: int = 20,
    horizon: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(arr_scaled)
    max_start = n - lookback - horizon + 1
    if max_start <= 0:
        return (
            np.empty((0, lookback, arr_scaled.shape[1]), dtype=np.float32),
            np.empty((0, arr_scaled.shape[1]), dtype=np.float32),
            np.empty((0, horizon), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    h_idx = np.arange(lookback)[None, :] + np.arange(max_start)[:, None]
    f_idx = np.arange(horizon)[None, :] + (np.arange(max_start) + lookback)[:, None]
    X = arr_scaled[h_idx].astype(np.float32)
    y_next = arr_scaled[np.arange(max_start) + lookback].astype(np.float32)
    y_t_hor = arr_scaled[f_idx, 0].astype(np.float32)
    y_lbl = labels[np.arange(max_start) + lookback].astype(np.int64)
    return X, y_next, y_t_hor, y_lbl


def _pinball_loss(q_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    q = torch.tensor([0.10, 0.50, 0.90], device=q_pred.device, dtype=q_pred.dtype).view(1, 1, 3)
    diff = target.unsqueeze(-1) - q_pred
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def benchmark_tum_scenario(
    scenario_dir: Path,
    lookback: int = 20,
    horizon: int = 10,
    epochs: int = 25,
    seed: int = 7,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sensors = SCENARIO_SENSORS[scenario_dir.name]
    train_files = sorted(
        p for p in scenario_dir.rglob("train_normal*.csv") if "Concentration" not in p.name
    )
    test_files = sorted(
        p for p in scenario_dir.rglob("test_anormal*.csv") if "Concentration" not in p.name
    )

    train_dfs = [_load_clean_run(p, sensors) for p in train_files]
    test_dfs = [_load_clean_run(p, sensors) for p in test_files]

    # Center each normal run on its own initial baseline, then fit scale strictly on training 75%
    tr_centered, va_centered = [], []
    tr_lbls, va_lbls = [], []
    for df in train_dfs:
        c_arr = _center_run(df, sensors)
        lbl = df[LABEL_COL].to_numpy(dtype=np.int64)
        cut = int(len(c_arr) * 0.75)
        tr_centered.append(c_arr[:cut])
        va_centered.append(c_arr[cut:])
        tr_lbls.append(lbl[:cut])
        va_lbls.append(lbl[cut:])

    tr_concat = np.concatenate(tr_centered, axis=0)
    # Robust per-channel scale (IQR / 1.35) with floor to avoid dividing by near-zero constant channels
    q75, q25 = np.percentile(tr_concat, [75, 25], axis=0)
    ch_scale = np.maximum((q75 - q25) / 1.349, np.std(tr_concat, axis=0) * 0.25)
    ch_scale = np.maximum(ch_scale, 0.15).astype(np.float32)
    t_scale = float(ch_scale[0])

    def build_set(arrays: list[np.ndarray], lbls: list[np.ndarray]):
        Xs, Yns, Yhs, Ls = [], [], [], []
        for arr, l in zip(arrays, lbls):
            scaled = np.clip(arr / ch_scale[None, :], -25.0, 25.0)
            X, yn, yh, yl = _make_windows(scaled, l, lookback, horizon)
            if len(X) > 0:
                Xs.append(X); Yns.append(yn); Yhs.append(yh); Ls.append(yl)
        return (
            np.concatenate(Xs, axis=0),
            np.concatenate(Yns, axis=0),
            np.concatenate(Yhs, axis=0),
            np.concatenate(Ls, axis=0),
        )

    X_tr, yn_tr, yh_tr, _ = build_set(tr_centered, tr_lbls)
    X_va, yn_va, yh_va, _ = build_set(va_centered, va_lbls)

    model = OperatingPointInvariantGRU(n_features=len(sensors), horizon=horizon).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(yn_tr), torch.from_numpy(yh_tr)),
        batch_size=256,
        shuffle=True,
    )

    best_val = float("inf")
    best_state = None
    for _ in range(1, epochs + 1):
        model.train()
        for xb, ynb, yhb in loader:
            xb, ynb, yhb = xb.to(device), ynb.to(device), yhb.to(device)
            opt.zero_grad()
            pn, pq = model(xb)
            loss = F.huber_loss(pn, ynb, delta=1.0) + 1.5 * _pinball_loss(pq, yhb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pn, pq = model(torch.from_numpy(X_va).to(device))
            v_loss = float(
                F.huber_loss(pn, torch.from_numpy(yn_va).to(device), delta=1.0)
                + 1.5 * _pinball_loss(pq, torch.from_numpy(yh_va).to(device))
            )
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # 1. Forecasting + CQR 80% Calibration on held-out real normal segments
    with torch.no_grad():
        va_next, va_q = model(torch.from_numpy(X_va).to(device))
        va_next_np = va_next.cpu().numpy()
        va_q_c = va_q.cpu().numpy() * t_scale
    yh_va_c = yh_va * t_scale

    mid = len(X_va) // 2
    cal_y, tst_y = yh_va_c[:mid], yh_va_c[mid:]
    cal_q, tst_q = va_q_c[:mid], va_q_c[mid:]
    cqr_off = np.array([
        float(np.quantile(np.maximum(cal_q[:, h, 0] - cal_y[:, h], cal_y[:, h] - cal_q[:, h, 2]), 0.80))
        for h in range(horizon)
    ])
    cov80 = float(np.mean((tst_y >= tst_q[:, :, 0] - cqr_off) & (tst_y <= tst_q[:, :, 2] + cqr_off)))

    last_t_c = X_va[mid:, -1, 0:1] * t_scale
    persist_c = np.repeat(last_t_c, horizon, axis=1)
    ridge = Ridge(alpha=50.0).fit(X_tr.reshape(len(X_tr), -1), yh_tr)
    ridge_c = ridge.predict(X_va[mid:].reshape(len(X_va) - mid, -1)) * t_scale

    forecast_metrics = {
        "persistence_t10_rmse_c": round(float(np.sqrt(mean_squared_error(tst_y[:, -1], persist_c[:, -1]))), 4),
        "ridge_t10_rmse_c": round(float(np.sqrt(mean_squared_error(tst_y[:, -1], ridge_c[:, -1]))), 4),
        "qgru_t1_rmse_c": round(float(np.sqrt(mean_squared_error(tst_y[:, 0], tst_q[:, 0, 1]))), 4),
        "qgru_t10_rmse_c": round(float(np.sqrt(mean_squared_error(tst_y[:, -1], tst_q[:, -1, 1]))), 4),
        "conformal_80pct_coverage": round(cov80, 4),
        "conformal_avg_width_c": round(float(np.mean((tst_q[:, :, 2] + cqr_off) - (tst_q[:, :, 0] - cqr_off))), 4),
    }

    # 2. Unsupervised Real-Plant Anomaly Detection:
    # Combine (a) 1-step GRU innovation residual + (b) centered operating-point deviation score
    val_innov = np.abs(yn_va - va_next_np)
    innov_scale = np.maximum(np.quantile(val_innov, 0.90, axis=0), 0.05)
    state_scale = np.maximum(np.quantile(np.abs(yn_va), 0.90, axis=0), 0.25)

    def compute_ewma_score(y_true_sc: np.ndarray, y_pred_sc: np.ndarray, lam: float = 0.20) -> np.ndarray:
        innov_norm = np.sqrt(np.mean((np.abs(y_true_sc - y_pred_sc) / innov_scale) ** 2, axis=1))
        state_norm = np.sqrt(np.mean((np.abs(y_true_sc) / state_scale) ** 2, axis=1))
        combined = 0.5 * innov_norm + 0.5 * state_norm
        ewma = np.zeros_like(combined)
        for i, v in enumerate(combined):
            ewma[i] = v if i == 0 else lam * v + (1.0 - lam) * ewma[i - 1]
        return ewma

    val_ewma = compute_ewma_score(yn_va, va_next_np)
    threshold = float(np.quantile(val_ewma, 0.985))

    all_scores, all_preds, all_labels = [], [], []
    per_exp = []
    for p, df in zip(test_files, test_dfs):
        c_arr = _center_run(df, sensors)
        scaled = np.clip(c_arr / ch_scale[None, :], -25.0, 25.0)
        lbl = df[LABEL_COL].to_numpy(dtype=np.int64)
        X_e, yn_e, _, l_e = _make_windows(scaled, lbl, lookback, horizon)
        if len(X_e) == 0:
            continue
        with torch.no_grad():
            pn_e = []
            for i in range(0, len(X_e), 512):
                pn_e.append(model(torch.from_numpy(X_e[i : i + 512]).to(device))[0].cpu().numpy())
            pn_e_arr = np.concatenate(pn_e, axis=0)

        ewma_s = compute_ewma_score(yn_e, pn_e_arr)
        pred_e = (ewma_s > threshold).astype(int)

        all_scores.append(ewma_s)
        all_preds.append(pred_e)
        all_labels.append(l_e)

        has_pos = int(np.sum(l_e == 1))
        has_neg = int(np.sum(l_e == 0))
        exp_auc = round(float(roc_auc_score(l_e, ewma_s)), 4) if (has_pos > 0 and has_neg > 0) else None
        per_exp.append({
            "experiment": f"{p.parent.name}/{p.name}",
            "rows": int(len(l_e)),
            "anomalous_rows": has_pos,
            "roc_auc": exp_auc,
            "recall": round(float(recall_score(l_e, pred_e, zero_division=0)), 4),
        })

    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)
    y_pred = np.concatenate(all_preds)

    anomaly_metrics = {
        "test_experiments": len(per_exp),
        "total_test_windows": int(len(y_true)),
        "total_anomalous_windows": int(np.sum(y_true == 1)),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_fdr": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "false_alarm_rate": round(float(np.mean(y_pred[y_true == 0])) if np.any(y_true == 0) else 0.0, 4),
    }

    return {
        "scenario": scenario_dir.name,
        "sensors_used": list(sensors),
        "train_normal_files": len(train_files),
        "train_windows": int(len(X_tr)),
        "forecast_metrics": forecast_metrics,
        "anomaly_detection_metrics": anomaly_metrics,
        "per_experiment": per_exp,
    }


def run_tum_validation(
    tum_root: Path = DEFAULT_TUM_ROOT,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scenarios = [
        tum_root / "ScenarioA_SingleComponent_Water",
        tum_root / "ScenarioB_BinaryComponent_n-butanolwater",
    ]
    results = {}
    for sc in scenarios:
        print(f"\nBenchmarking REAL physical plant data (OP-invariant): {sc.name} ...", flush=True)
        res = benchmark_tum_scenario(sc)
        results[sc.name] = res
        fm = res["forecast_metrics"]
        am = res["anomaly_detection_metrics"]
        print(
            f"  [Forecast]  Persist t+10={fm['persistence_t10_rmse_c']:.4f}C | "
            f"Ridge t+10={fm['ridge_t10_rmse_c']:.4f}C | "
            f"QGRU t+10={fm['qgru_t10_rmse_c']:.4f}C | "
            f"CQR 80% Cov={fm['conformal_80pct_coverage']*100:.2f}%",
            flush=True,
        )
        print(
            f"  [Anomalies] ROC-AUC={am['roc_auc']:.4f} | F1={am['f1_score']:.4f} | "
            f"Precision={am['precision']*100:.1f}% | Recall(FDR)={am['recall_fdr']*100:.1f}% | "
            f"FAR={am['false_alarm_rate']*100:.2f}%",
            flush=True,
        )

    report = {
        "dataset": "TUM Campus Straubing Real Continuous Distillation Plant (Zenodo 10.5281/zenodo.17628963)",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "scenarios": results,
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "tum_real_plant_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved real-plant TUM benchmark -> {out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Digital Twin on REAL TUM Continuous Distillation Plant data.")
    parser.add_argument("--tum-root", type=Path, default=DEFAULT_TUM_ROOT)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()
    run_tum_validation(args.tum_root, args.artifacts_dir)


if __name__ == "__main__":
    main()
