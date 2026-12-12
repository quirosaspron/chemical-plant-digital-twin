"""Training, conformal calibration, and multi-horizon benchmark for the TEP Digital Twin.

Trains a 10-step (30-minute) Conditional Seq2Seq Quantile GRU outputting non-crossing
[q10, q50, q90] forecasts conditioned on planned/future valve trajectories, calibrates
80% prediction intervals via Split-Conformal Quantile Regression (CQR) on validation runs,
and saves fault-free residual statistics for downstream EWMA/CUSUM fault detection.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

from digital_twin.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_TEP_CSV, TrainConfig
from digital_twin.data import prepare_tep_data, scaler_to_dict
from digital_twin.models import (
    Seq2SeqQuantileGRU,
    compute_conformal_offsets,
    fit_multistep_ridge,
    pinball_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inverse_temp(arr_scaled: np.ndarray, y_scaler: Any) -> np.ndarray:
    return arr_scaled * float(y_scaler.scale_[0]) + float(y_scaler.mean_[0])


def predict_quantiles_c(
    model: Seq2SeqQuantileGRU,
    X: np.ndarray,
    U: np.ndarray,
    y_scaler: Any,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return (N, H, 3) predicted [q10, q50, q90] in degC."""
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device)
            ub = torch.from_numpy(U[start : start + batch_size]).to(device)
            preds.append(model(xb, ub).cpu().numpy())
    raw = np.concatenate(preds, axis=0)
    return inverse_temp(raw, y_scaler)


def horizon_metrics(
    y_true_c: np.ndarray,
    y_pred_c: np.ndarray,
    horizons: tuple[int, ...] = (1, 5, 10),
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for h in horizons:
        if h > y_true_c.shape[1]:
            continue
        yt = y_true_c[:, h - 1]
        yp = y_pred_c[:, h - 1]
        out[f"t+{h}"] = {
            "mae_c": round(float(mean_absolute_error(yt, yp)), 5),
            "rmse_c": round(float(np.sqrt(mean_squared_error(yt, yp))), 5),
        }
    out["avg_all"] = {
        "mae_c": round(float(mean_absolute_error(y_true_c.ravel(), y_pred_c.ravel())), 5),
        "rmse_c": round(float(np.sqrt(mean_squared_error(y_true_c.ravel(), y_pred_c.ravel()))), 5),
    }
    return out


def interval_metrics(
    y_true_c: np.ndarray,
    q_pred_c: np.ndarray,
    offsets: np.ndarray,
    horizons: tuple[int, ...] = (1, 5, 10),
) -> dict[str, dict[str, float]]:
    lo = q_pred_c[:, :, 0] - offsets[None, :]
    hi = q_pred_c[:, :, 2] + offsets[None, :]
    covered = (y_true_c >= lo) & (y_true_c <= hi)
    width = hi - lo

    out: dict[str, dict[str, float]] = {}
    for h in horizons:
        if h > y_true_c.shape[1]:
            continue
        out[f"t+{h}"] = {
            "coverage": round(float(np.mean(covered[:, h - 1])), 4),
            "avg_width_c": round(float(np.mean(width[:, h - 1])), 4),
            "conformal_offset_c": round(float(offsets[h - 1]), 5),
        }
    out["avg_all"] = {
        "coverage": round(float(np.mean(covered)), 4),
        "avg_width_c": round(float(np.mean(width)), 4),
    }
    return out


def train_multistep_gru(cfg: TrainConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Preparing {cfg.horizon_samples}-step TEP dataset from {cfg.csv_path} on device={device} ...",
        flush=True,
    )

    data = prepare_tep_data(cfg)
    print(
        f"Windows built | train={len(data.X_train):,} | val={len(data.X_val):,} | "
        f"test={len(data.X_test):,} | lookback={cfg.lookback} | horizon={cfg.horizon_samples}",
        flush=True,
    )

    model = Seq2SeqQuantileGRU(
        n_features=len(cfg.features),
        n_actuators=len(cfg.actuators),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-4)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data.X_train),
            torch.from_numpy(data.U_train),
            torch.from_numpy(data.y_train),
        ),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data.X_val),
            torch.from_numpy(data.U_val),
            torch.from_numpy(data.y_val),
        ),
        batch_size=1024,
        shuffle=False,
    )

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: dict[str, list[float]] = {"train_pinball": [], "val_pinball": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for xb, ub, yb in train_loader:
            xb, ub, yb = xb.to(device), ub.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb, ub)
            loss = pinball_loss(preds, yb, cfg.quantiles)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for xb, ub, yb in val_loader:
                xb, ub, yb = xb.to(device), ub.to(device), yb.to(device)
                val_losses.append(float(pinball_loss(model(xb, ub), yb, cfg.quantiles).item()))

        avg_tr = float(np.mean(train_losses))
        avg_va = float(np.mean(val_losses))
        history["train_pinball"].append(round(avg_tr, 6))
        history["val_pinball"].append(round(avg_va, 6))

        if avg_va < best_val:
            best_val = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"[Seq2Seq-QGRU] Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"train_pinball={avg_tr:.5f} | val_pinball={avg_va:.5f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Split-Conformal Calibration on held-out validation runs (75 independent runs)
    y_val_c = inverse_temp(data.y_val, data.y_scaler)
    q_val_c = predict_quantiles_c(model, data.X_val, data.U_val, data.y_scaler, device)
    conformal_offsets = compute_conformal_offsets(y_val_c, q_val_c, alpha=cfg.conformal_alpha)

    # Fault-free 1-step residual statistics on validation runs (for EWMA/CUSUM fault detector)
    val_resid_1step = y_val_c[:, 0] - q_val_c[:, 0, 1]
    resid_stats = {
        "mean_c": round(float(np.mean(val_resid_1step)), 6),
        "std_c": round(float(np.std(val_resid_1step)), 6),
        "abs_p95_c": round(float(np.quantile(np.abs(val_resid_1step), 0.95)), 5),
        "abs_p99_c": round(float(np.quantile(np.abs(val_resid_1step), 0.99)), 5),
    }

    # Evaluate on held-out test runs (75 independent runs)
    y_test_c = inverse_temp(data.y_test, data.y_scaler)
    q_test_c = predict_quantiles_c(model, data.X_test, data.U_test, data.y_scaler, device)

    # Baselines: Persistence & Multi-step Lagged Ridge
    last_t_c = inverse_temp(data.X_test[:, -1, 0:1], data.y_scaler)
    persist_pred_c = np.repeat(last_t_c, cfg.horizon_samples, axis=1)

    ridge = fit_multistep_ridge(data.X_train, data.U_train, data.y_train, alpha=25.0)
    test_flat = np.hstack([data.X_test.reshape(len(data.X_test), -1), data.U_test.reshape(len(data.U_test), -1)])
    ridge_pred_c = inverse_temp(ridge.predict(test_flat), data.y_scaler)

    # Also test open-loop (constant held valves) Seq2Seq forecast
    u_const = np.repeat(data.X_test[:, -1:, [6, 7]], cfg.horizon_samples, axis=1)
    q_test_openloop_c = predict_quantiles_c(model, data.X_test, u_const, data.y_scaler, device)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    weights_path = cfg.artifacts_dir / "seq2seq_quantile_gru.pt"
    torch.save(model.state_dict(), weights_path)

    metadata = {
        "model_type": "Seq2SeqQuantileGRU",
        "device_trained": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "config": {
            "lookback": cfg.lookback,
            "horizon_samples": cfg.horizon_samples,
            "quantiles": list(cfg.quantiles),
            "conformal_alpha": cfg.conformal_alpha,
            "features": list(cfg.features),
            "actuators": list(cfg.actuators),
            "target": cfg.target,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "epochs": cfg.epochs,
            "seed": cfg.seed,
            "train_runs": cfg.train_runs,
            "val_runs": cfg.val_runs,
            "test_runs": len(data.test_run_ids),
        },
        "test_run_ids": data.test_run_ids[:20],
        "scalers": {
            "x": scaler_to_dict(data.x_scaler),
            "y": scaler_to_dict(data.y_scaler),
        },
        "conformal_offsets_c": [round(float(v), 6) for v in conformal_offsets],
        "val_residual_stats_1step": resid_stats,
        "multistep_test_metrics": {
            "persistence": horizon_metrics(y_test_c, persist_pred_c),
            "lagged_ridge": horizon_metrics(y_test_c, ridge_pred_c),
            "seq2seq_qgru_median": horizon_metrics(y_test_c, q_test_c[:, :, 1]),
            "seq2seq_qgru_openloop_median": horizon_metrics(y_test_c, q_test_openloop_c[:, :, 1]),
        },
        "conformal_interval_test_metrics_80pct": interval_metrics(
            y_test_c, q_test_c, conformal_offsets
        ),
        "training_history": {
            "best_val_pinball": round(best_val, 6),
        },
    }

    meta_path = cfg.artifacts_dir / "multistep_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Multi-Step Held-Out TEP Benchmark (RMSE in degC) ===", flush=True)
    print(f"{'Model':30s} | {'t+1 (3m)':>10s} | {'t+5 (15m)':>10s} | {'t+10 (30m)':>10s} | {'Avg All':>10s}", flush=True)
    print("-" * 82, flush=True)
    for name, m in metadata["multistep_test_metrics"].items():
        print(
            f"{name:30s} | {m['t+1']['rmse_c']:10.5f} | {m['t+5']['rmse_c']:10.5f} | "
            f"{m['t+10']['rmse_c']:10.5f} | {m['avg_all']['rmse_c']:10.5f}",
            flush=True,
        )

    print("\n=== Calibrated 80% Conformal Prediction Intervals (Held-Out Test) ===", flush=True)
    for h_key, m in metadata["conformal_interval_test_metrics_80pct"].items():
        print(f"  {h_key:8s} -> coverage={m['coverage']*100:5.2f}% | avg_width={m['avg_width_c']:.4f} C", flush=True)

    print(f"\nSaved Seq2SeqQuantileGRU -> {weights_path}", flush=True)
    print(f"Saved multi-step metadata -> {meta_path}", flush=True)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 10-step Conditional Quantile GRU on TEP.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_TEP_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        csv_path=args.csv,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    train_multistep_gru(cfg)


if __name__ == "__main__":
    main()
