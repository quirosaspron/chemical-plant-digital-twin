"""Real-time GRU inference engine and safety-interlocked advisory controller."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from digital_twin.config import (
    DEFAULT_ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    PT100_FAULT_SENTINEL,
    SafetyLimits,
)
from digital_twin.data import scaler_from_dict
from digital_twin.models import StripperGRU


@dataclass(frozen=True)
class AdvisoryResult:
    """Structured output consumed by the Operator Console and historian."""

    status: str  # "WARMING_UP" | "ADVISORY" | "HOLD" | "FAULT"
    reason: str
    current_temp_c: float
    predicted_temp_c: float | None
    residual_c: float | None
    recommendation: str
    next_steam_valve: float | None
    next_liquid_valve: float | None
    desired_range_c: tuple[float, float]
    buffer_fill: int
    buffer_required: int


class DigitalTwinAdvisor:
    """Rolling-window GRU forecaster with hard industrial safety interlocks.

    All recommendations are strictly advisory and bounded to +/- 3% valve steps.
    """

    def __init__(
        self,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
        safety: SafetyLimits | None = None,
        device: str | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.safety = safety or SafetyLimits()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        meta_path = self.artifacts_dir / "metadata.json"
        weights_path = self.artifacts_dir / "gru_digital_twin.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Trained artifacts not found in {self.artifacts_dir}. "
                "Run `python scripts/run_train.py` first."
            )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = self.metadata["config"]
        self.lookback: int = int(cfg["lookback"])
        self.features: tuple[str, ...] = tuple(cfg["features"])
        self.selected_model_name: str = str(self.metadata["selected_model"])

        self.x_scaler = scaler_from_dict(self.metadata["scalers"]["x"])
        self.y_scaler = scaler_from_dict(self.metadata["scalers"]["y"])

        self.model = StripperGRU(
            n_features=len(self.features),
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
        ).to(self.device)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        self.buffer: deque[dict[str, float]] = deque(maxlen=self.lookback)
        self._last_prediction_c: float | None = None

    def reset(self) -> None:
        self.buffer.clear()
        self._last_prediction_c = None

    def _predict_window(self, rows: list[dict[str, float]]) -> float:
        mat = np.array(
            [[row[col] for col in self.features] for row in rows],
            dtype=np.float32,
        )
        scaled = self.x_scaler.transform(mat)
        x_tensor = torch.from_numpy(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_scaled = self.model(x_tensor).cpu().numpy()
        return float(self.y_scaler.inverse_transform(pred_scaled)[0, 0])

    def update(self, row: dict[str, float]) -> AdvisoryResult:
        """Ingest one synchronized sensor/actuator frame and compute advisory output."""
        temp_c = float(row["stripper_temp"])
        pressure = float(row["stripper_pressure"])
        level = float(row["stripper_level"])

        # 1. Hard PT100 sensor fault guard (MAX31865 emits -999.00 on RTD fault)
        if temp_c <= PT100_FAULT_SENTINEL + 1.0 or not np.isfinite(temp_c):
            return AdvisoryResult(
                status="FAULT",
                reason="PT100 RTD fault sentinel (-999 C) detected; inference halted",
                current_temp_c=temp_c,
                predicted_temp_c=None,
                residual_c=None,
                recommendation="HOLD — Inspect MAX31865 / PT100 wiring",
                next_steam_valve=None,
                next_liquid_valve=None,
                desired_range_c=self.safety.temp_target_band_c,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        residual_c = (
            round(temp_c - self._last_prediction_c, 3)
            if self._last_prediction_c is not None
            else None
        )

        clean_row = {col: float(row[col]) for col in FEATURE_COLUMNS}
        self.buffer.append(clean_row)

        # 2. Warm-up guard until full lookback window is populated
        if len(self.buffer) < self.lookback:
            return AdvisoryResult(
                status="WARMING_UP",
                reason=f"Collecting rolling history ({len(self.buffer)}/{self.lookback} samples)",
                current_temp_c=temp_c,
                predicted_temp_c=None,
                residual_c=residual_c,
                recommendation="WAIT — Populating lookback window",
                next_steam_valve=clean_row["stripper_steam_valve"],
                next_liquid_valve=clean_row["stripper_liquid_valve"],
                desired_range_c=self.safety.temp_target_band_c,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        # Predict baseline next-step temperature (no valve change)
        history_list = list(self.buffer)
        baseline_pred_c = self._predict_window(history_list)
        self._last_prediction_c = baseline_pred_c

        # 3. Hard process safety interlocks (pressure, level, extreme temperature)
        p_lo, p_hi = self.safety.pressure_limits
        if not (p_lo <= pressure <= p_hi):
            return AdvisoryResult(
                status="HOLD",
                reason=f"Pressure {pressure:.1f} outside interlock bounds [{p_lo:.0f}, {p_hi:.0f}]",
                current_temp_c=temp_c,
                predicted_temp_c=round(baseline_pred_c, 3),
                residual_c=residual_c,
                recommendation="HOLD — Verify column pressure relief / interlocks",
                next_steam_valve=clean_row["stripper_steam_valve"],
                next_liquid_valve=clean_row["stripper_liquid_valve"],
                desired_range_c=self.safety.temp_target_band_c,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        l_lo, l_hi = self.safety.level_limits
        if not (l_lo <= level <= l_hi):
            return AdvisoryResult(
                status="HOLD",
                reason=f"Level {level:.1f} outside interlock bounds [{l_lo:.0f}, {l_hi:.0f}]",
                current_temp_c=temp_c,
                predicted_temp_c=round(baseline_pred_c, 3),
                residual_c=residual_c,
                recommendation="HOLD — Verify bottom sump level control",
                next_steam_valve=clean_row["stripper_steam_valve"],
                next_liquid_valve=clean_row["stripper_liquid_valve"],
                desired_range_c=self.safety.temp_target_band_c,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        t_lo_alm, t_hi_alm = self.safety.temp_alarm_c
        if not (t_lo_alm <= temp_c <= t_hi_alm):
            return AdvisoryResult(
                status="HOLD",
                reason=f"Temperature {temp_c:.2f} C outside alarm limits [{t_lo_alm:.1f}, {t_hi_alm:.1f}]",
                current_temp_c=temp_c,
                predicted_temp_c=round(baseline_pred_c, 3),
                residual_c=residual_c,
                recommendation="HOLD — Manual operator intervention required",
                next_steam_valve=clean_row["stripper_steam_valve"],
                next_liquid_valve=clean_row["stripper_liquid_valve"],
                desired_range_c=self.safety.temp_target_band_c,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        # 4. Bounded +/- 3% candidate search over steam & liquid valves
        low, high = self.safety.temp_target_band_c
        step = self.safety.max_valve_step_frac
        base_steam = clean_row["stripper_steam_valve"]
        base_liquid = clean_row["stripper_liquid_valve"]

        candidates = [(0.0, 0.0), (+step, 0.0), (-step, 0.0), (0.0, +step), (0.0, -step)]
        scored: list[tuple[float, float, float, float, float]] = []

        for steam_frac, liquid_frac in candidates:
            if steam_frac == 0.0 and liquid_frac == 0.0:
                pred_c = baseline_pred_c
            else:
                cand_hist = [dict(r) for r in history_list]
                cand_hist[-1]["stripper_steam_valve"] = base_steam * (1.0 + steam_frac)
                cand_hist[-1]["stripper_liquid_valve"] = base_liquid * (1.0 + liquid_frac)
                pred_c = self._predict_window(cand_hist)

            band_err = 0.0 if low <= pred_c <= high else min(abs(pred_c - low), abs(pred_c - high))
            effort = abs(steam_frac) + abs(liquid_frac)
            scored.append((band_err, effort, pred_c, steam_frac, liquid_frac))

        _, _, best_pred_c, best_steam_frac, best_liquid_frac = min(scored)
        if best_steam_frac == 0.0 and best_liquid_frac == 0.0:
            action = "HOLD VALVES — Forecast within target band"
            reason = f"Forecast {best_pred_c:.2f} C inside [{low:.1f}, {high:.1f}] C"
        else:
            parts = []
            if best_steam_frac != 0.0:
                parts.append(f"Steam valve {best_steam_frac:+.0%}")
            if best_liquid_frac != 0.0:
                parts.append(f"Liquid valve {best_liquid_frac:+.0%}")
            action = " | ".join(parts)
            reason = f"Baseline {baseline_pred_c:.2f} C drifting; advisory -> {best_pred_c:.2f} C"

        return AdvisoryResult(
            status="ADVISORY",
            reason=reason,
            current_temp_c=temp_c,
            predicted_temp_c=round(baseline_pred_c, 3),
            residual_c=residual_c,
            recommendation=action,
            next_steam_valve=round(base_steam * (1.0 + best_steam_frac), 2),
            next_liquid_valve=round(base_liquid * (1.0 + best_liquid_frac), 2),
            desired_range_c=self.safety.temp_target_band_c,
            buffer_fill=len(self.buffer),
            buffer_required=self.lookback,
        )
