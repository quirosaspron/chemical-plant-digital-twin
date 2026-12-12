"""TEP stripper dataset loading, run-level splitting, multi-step sequence building, and scaler I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from digital_twin.config import (
    ACTUATOR_INDICES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrainConfig,
)


@dataclass
class PreparedTEPData:
    """Leakage-free train/val/test splits for multi-step conditional forecasting."""

    train_raw: pd.DataFrame
    val_raw: pd.DataFrame
    test_raw: pd.DataFrame
    X_train: np.ndarray        # (N, lookback, n_features)
    U_train: np.ndarray        # (N, horizon, 2) future valve commands (scaled)
    y_train: np.ndarray        # (N, horizon) future stripper_temp (scaled)
    X_val: np.ndarray
    U_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    U_test: np.ndarray
    y_test: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    test_run_ids: list[float]


def load_stripper_dataframe(csv_path: Path) -> pd.DataFrame:
    """Load the TEP stripper CSV and validate the required feature contract."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"TEP dataset not found at {csv_path}. "
            "Expected TEP/stripper_data.csv in the repository."
        )
    df = pd.read_csv(csv_path)
    required = {"simulationRun", "sample", *FEATURE_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"TEP CSV is missing required columns: {sorted(missing)}")
    return df.sort_values(["simulationRun", "sample"]).reset_index(drop=True)


def build_multistep_sequences(
    df: pd.DataFrame,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    lookback: int,
    horizon: int = 10,
    features: Iterable[str] = FEATURE_COLUMNS,
    target: str = TARGET_COLUMN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create vectorized sliding windows strictly within each independent simulationRun.

    Returns:
        X: (N, lookback, n_features) scaled past sensor + actuator history
        U: (N, horizon, 2) scaled future liquid/steam valve commands
        y: (N, horizon) scaled future target temperatures
    """
    feature_list = list(features)
    xs: list[np.ndarray] = []
    us: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    liq_idx, stm_idx = ACTUATOR_INDICES

    for _, run_df in df.groupby("simulationRun", sort=False):
        x_scaled = x_scaler.transform(run_df[feature_list].to_numpy(dtype=np.float32)).astype(np.float32)
        y_scaled = y_scaler.transform(run_df[[target]].to_numpy(dtype=np.float32)).ravel().astype(np.float32)
        n = len(run_df)
        max_start = n - lookback - horizon + 1
        if max_start <= 0:
            continue

        # Fast stride-based slicing via index broadcasting
        hist_idx = np.arange(lookback)[None, :] + np.arange(max_start)[:, None]
        fut_idx = np.arange(horizon)[None, :] + (np.arange(max_start) + lookback)[:, None]

        xs.append(x_scaled[hist_idx])
        us.append(x_scaled[fut_idx][:, :, [liq_idx, stm_idx]])
        ys.append(y_scaled[fut_idx])

    return (
        np.concatenate(xs, axis=0),
        np.concatenate(us, axis=0),
        np.concatenate(ys, axis=0),
    )


def prepare_tep_data(cfg: TrainConfig) -> PreparedTEPData:
    """Split TEP by independent simulationRun (no temporal leakage) and fit scalers on train only."""
    df = load_stripper_dataframe(cfg.csv_path)
    run_ids = df["simulationRun"].drop_duplicates().to_numpy()

    rng = np.random.default_rng(cfg.seed)
    shuffled = rng.permutation(run_ids)

    n_train = min(cfg.train_runs, len(shuffled) - 2)
    n_val = min(cfg.val_runs, len(shuffled) - n_train - 1)
    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = list(shuffled[n_train + n_val :])
    test_id_set = set(test_ids)

    train_raw = df[df["simulationRun"].isin(train_ids)].reset_index(drop=True)
    val_raw = df[df["simulationRun"].isin(val_ids)].reset_index(drop=True)
    test_raw = df[df["simulationRun"].isin(test_id_set)].reset_index(drop=True)

    feature_list = list(cfg.features)
    x_scaler = StandardScaler().fit(train_raw[feature_list].to_numpy(dtype=np.float32))
    y_scaler = StandardScaler().fit(train_raw[[cfg.target]].to_numpy(dtype=np.float32))

    X_train, U_train, y_train = build_multistep_sequences(
        train_raw, x_scaler, y_scaler, cfg.lookback, cfg.horizon_samples, cfg.features, cfg.target
    )
    X_val, U_val, y_val = build_multistep_sequences(
        val_raw, x_scaler, y_scaler, cfg.lookback, cfg.horizon_samples, cfg.features, cfg.target
    )
    X_test, U_test, y_test = build_multistep_sequences(
        test_raw, x_scaler, y_scaler, cfg.lookback, cfg.horizon_samples, cfg.features, cfg.target
    )

    return PreparedTEPData(
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        X_train=X_train,
        U_train=U_train,
        y_train=y_train,
        X_val=X_val,
        U_val=U_val,
        y_val=y_val,
        X_test=X_test,
        U_test=U_test,
        y_test=y_test,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        test_run_ids=[float(r) for r in test_ids],
    )


def scaler_to_dict(scaler: StandardScaler) -> dict[str, list[float]]:
    """Serialize a fitted StandardScaler to plain JSON-safe floats."""
    return {
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
    }


def scaler_from_dict(payload: dict[str, list[float]]) -> StandardScaler:
    """Reconstruct a fitted StandardScaler from serialized mean/scale vectors."""
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler
