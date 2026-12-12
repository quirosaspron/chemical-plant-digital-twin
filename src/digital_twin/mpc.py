"""Receding-horizon Multi-Step Risk-Aware MPC Advisory Optimizer.

Optimizes a 10-step (30-minute) blocked sequence of steam & liquid valve commands
directly through the differentiable Seq2SeqQuantileGRU decoder, minimizing:
  - Setpoint tracking error on the median forecast q50(t+1..t+10)
  - Chance-constrained risk penalty when calibrated [q10, q90] breach the target band
  - Valve slew-rate penalty ||u(t+h) - u(t+h-1)||^2 for smooth industrial actuation

All moves are projected onto hard valve position bounds and +/- 3% per-step slew limits,
and gated by hard process/sensor safety interlocks.
"""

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
from digital_twin.fault_detection import FaultAlert, ResidualFaultDetector
from digital_twin.models import Seq2SeqQuantileGRU


@dataclass(frozen=True)
class MPCAdvisoryResult:
    """Full operator-facing forecast, uncertainty bands, fault status, and MPC recommendation."""

    status: str  # "WARMING_UP" | "ADVISORY" | "HOLD" | "FAULT"
    reason: str
    current_temp_c: float
    setpoint_c: float
    # 10-step calibrated trajectories in degC (length = horizon, or empty if warming up/fault)
    baseline_q10_c: list[float]
    baseline_q50_c: list[float]
    baseline_q90_c: list[float]
    optimized_q10_c: list[float]
    optimized_q50_c: list[float]
    optimized_q90_c: list[float]
    # First-step receding-horizon advisory move
    recommendation: str
    current_steam_valve: float
    current_liquid_valve: float
    next_steam_valve: float | None
    next_liquid_valve: float | None
    steam_delta_pct: float
    liquid_delta_pct: float
    # Online EWMA + CUSUM fault status
    fault_alert: FaultAlert | None
    buffer_fill: int
    buffer_required: int


class MultiStepMPCAdvisor:
    """Receding-horizon neural MPC advisor with conformal uncertainty & EWMA/CUSUM monitoring."""

    def __init__(
        self,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
        safety: SafetyLimits | None = None,
        device: str | None = None,
        w_track: float = 1.0,
        w_risk: float = 2.5,
        w_slew: float = 0.25,
        opt_steps: int = 20,
        opt_lr: float = 0.08,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.safety = safety or SafetyLimits()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.w_track = w_track
        self.w_risk = w_risk
        self.w_slew = w_slew
        self.opt_steps = opt_steps
        self.opt_lr = opt_lr

        meta_path = self.artifacts_dir / "multistep_metadata.json"
        weights_path = self.artifacts_dir / "seq2seq_quantile_gru.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Multi-step artifacts not found in {self.artifacts_dir}. "
                "Run `python scripts/run_train.py` first."
            )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = self.metadata["config"]
        self.lookback = int(cfg["lookback"])
        self.horizon = int(cfg["horizon_samples"])
        self.features = tuple(cfg["features"])

        self.x_scaler = scaler_from_dict(self.metadata["scalers"]["x"])
        self.y_scaler = scaler_from_dict(self.metadata["scalers"]["y"])
        self.conformal_offsets_c = np.asarray(self.metadata["conformal_offsets_c"], dtype=np.float32)

        self.model = Seq2SeqQuantileGRU(
            n_features=len(self.features),
            n_actuators=len(cfg["actuators"]),
            hidden_size=int(cfg["hidden_size"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        self.model.eval()
        # Freeze model weights so gradients only flow to the candidate valve trajectory
        for p in self.model.parameters():
            p.requires_grad_(False)

        resid_stats = self.metadata["val_residual_stats_1step"]
        self.fault_detector = ResidualFaultDetector(
            resid_mean_c=resid_stats["mean_c"],
            resid_std_c=resid_stats["std_c"],
        )

        self.buffer: deque[dict[str, float]] = deque(maxlen=self.lookback)
        self._last_pred_1step_c: float | None = None

        # Pre-cached tensors for fast MPC rollout
        self._y_mean = float(self.y_scaler.mean_[0])
        self._y_scale = float(self.y_scaler.scale_[0])
        self._u_mean = torch.tensor(self.x_scaler.mean_[[6, 7]], device=self.device, dtype=torch.float32)
        self._u_scale = torch.tensor(self.x_scaler.scale_[[6, 7]], device=self.device, dtype=torch.float32)
        self._cqr_t = torch.tensor(self.conformal_offsets_c, device=self.device, dtype=torch.float32)

    def reset(self) -> None:
        self.buffer.clear()
        self.fault_detector.reset()
        self._last_pred_1step_c = None

    def _encode_history(self) -> torch.Tensor:
        mat = np.array([[r[c] for c in self.features] for r in self.buffer], dtype=np.float32)
        scaled = self.x_scaler.transform(mat).astype(np.float32)
        return torch.from_numpy(scaled).unsqueeze(0).to(self.device)

    def _rollout_degc(self, x_hist: torch.Tensor, u_eng: torch.Tensor) -> torch.Tensor:
        """Roll out calibrated [q10, q50, q90] in degC for engineering-unit valve plan u_eng (1, H, 2)."""
        u_scaled = (u_eng - self._u_mean) / self._u_scale
        q_scaled = self.model(x_hist, u_scaled)  # (1, H, 3)
        q_c = q_scaled * self._y_scale + self._y_mean
        lo = q_c[:, :, 0] - self._cqr_t.unsqueeze(0)
        med = q_c[:, :, 1]
        hi = q_c[:, :, 2] + self._cqr_t.unsqueeze(0)
        return torch.stack([lo, med, hi], dim=-1)

    def _optimize_valve_plan(
        self, x_hist: torch.Tensor, base_liquid: float, base_steam: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optimize 3-block receding-horizon valve plan over H=10 steps with hard slew & box bounds."""
        u0 = torch.tensor([base_liquid, base_steam], device=self.device, dtype=torch.float32)
        max_step = torch.tensor(
            [base_liquid * self.safety.max_valve_step_frac, base_steam * self.safety.max_valve_step_frac],
            device=self.device,
            dtype=torch.float32,
        )
        u_min = torch.tensor(
            [self.safety.liquid_valve_bounds[0], self.safety.steam_valve_bounds[0]],
            device=self.device,
            dtype=torch.float32,
        )
        u_max = torch.tensor(
            [self.safety.liquid_valve_bounds[1], self.safety.steam_valve_bounds[1]],
            device=self.device,
            dtype=torch.float32,
        )

        # Baseline (constant held valves)
        u_const = u0.view(1, 1, 2).expand(1, self.horizon, 2)
        with torch.no_grad():
            base_q = self._rollout_degc(x_hist, u_const)[0].cpu().numpy()

        # 3 control move blocks across the 10-step horizon: [steps 0-1], [steps 2-4], [steps 5-9]
        # Optimizing incremental moves delta_blocks in [-max_step, +max_step]
        delta_blocks = torch.zeros((3, 2), device=self.device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([delta_blocks], lr=self.opt_lr)

        sp = self.safety.temp_setpoint_c
        lo_band, hi_band = self.safety.temp_target_band_c

        def build_plan(deltas: torch.Tensor) -> torch.Tensor:
            d_clamped = torch.clamp(deltas, -max_step, max_step)
            u_b1 = torch.clamp(u0 + d_clamped[0], u_min, u_max)
            u_b2 = torch.clamp(u_b1 + d_clamped[1], u_min, u_max)
            u_b3 = torch.clamp(u_b2 + d_clamped[2], u_min, u_max)
            plan = torch.stack(
                [u_b1, u_b1, u_b2, u_b2, u_b2, u_b3, u_b3, u_b3, u_b3, u_b3][: self.horizon],
                dim=0,
            )
            return plan.unsqueeze(0)

        with torch.backends.cudnn.flags(enabled=False):
            for _ in range(self.opt_steps):
                opt.zero_grad()
                u_plan = build_plan(delta_blocks)
                q_c = self._rollout_degc(x_hist, u_plan)[0]  # (H, 3)

                track_cost = torch.mean((q_c[:, 1] - sp) ** 2)
                risk_hi = torch.relu(q_c[:, 2] - hi_band) ** 2
                risk_lo = torch.relu(lo_band - q_c[:, 0]) ** 2
                risk_cost = torch.mean(risk_hi + risk_lo)
                slew_cost = torch.mean((delta_blocks / (max_step + 1e-6)) ** 2)

                loss = self.w_track * track_cost + self.w_risk * risk_cost + self.w_slew * slew_cost
                loss.backward()
                opt.step()
                with torch.no_grad():
                    delta_blocks.clamp_(-max_step, max_step)

        with torch.no_grad():
            final_plan = build_plan(delta_blocks)
            opt_q = self._rollout_degc(x_hist, final_plan)[0].cpu().numpy()
            first_u = final_plan[0, 0].cpu().numpy()

        return base_q, opt_q, first_u

    def update(self, row: dict[str, float]) -> MPCAdvisoryResult:
        """Ingest one synchronized sensor frame, update EWMA/CUSUM, and run receding-horizon MPC."""
        temp_c = float(row["stripper_temp"])
        pressure = float(row["stripper_pressure"])
        level = float(row["stripper_level"])
        base_liquid = float(row["stripper_liquid_valve"])
        base_steam = float(row["stripper_steam_valve"])

        # 1. Hard PT100 fault guard
        if temp_c <= PT100_FAULT_SENTINEL + 1.0 or not np.isfinite(temp_c):
            return MPCAdvisoryResult(
                status="FAULT",
                reason="PT100 RTD fault sentinel (-999 C) detected; MPC halted",
                current_temp_c=temp_c,
                setpoint_c=self.safety.temp_setpoint_c,
                baseline_q10_c=[],
                baseline_q50_c=[],
                baseline_q90_c=[],
                optimized_q10_c=[],
                optimized_q50_c=[],
                optimized_q90_c=[],
                recommendation="HOLD — Inspect MAX31865 / PT100 sensor",
                current_steam_valve=base_steam,
                current_liquid_valve=base_liquid,
                next_steam_valve=None,
                next_liquid_valve=None,
                steam_delta_pct=0.0,
                liquid_delta_pct=0.0,
                fault_alert=None,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        # Update online EWMA + CUSUM fault detector against previous 1-step forecast
        fault_alert = (
            self.fault_detector.update(temp_c, self._last_pred_1step_c)
            if self._last_pred_1step_c is not None
            else None
        )

        clean_row = {col: float(row[col]) for col in FEATURE_COLUMNS}
        self.buffer.append(clean_row)

        # 2. Warm-up guard
        if len(self.buffer) < self.lookback:
            return MPCAdvisoryResult(
                status="WARMING_UP",
                reason=f"Populating rolling lookback ({len(self.buffer)}/{self.lookback} samples)",
                current_temp_c=temp_c,
                setpoint_c=self.safety.temp_setpoint_c,
                baseline_q10_c=[],
                baseline_q50_c=[],
                baseline_q90_c=[],
                optimized_q10_c=[],
                optimized_q50_c=[],
                optimized_q90_c=[],
                recommendation="WAIT — Collecting process history",
                current_steam_valve=base_steam,
                current_liquid_valve=base_liquid,
                next_steam_valve=base_steam,
                next_liquid_valve=base_liquid,
                steam_delta_pct=0.0,
                liquid_delta_pct=0.0,
                fault_alert=fault_alert,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        x_hist = self._encode_history()
        u0 = torch.tensor([base_liquid, base_steam], device=self.device, dtype=torch.float32)
        with torch.no_grad():
            base_q = self._rollout_degc(
                x_hist, u0.view(1, 1, 2).expand(1, self.horizon, 2)
            )[0].cpu().numpy()
        self._last_pred_1step_c = float(base_q[0, 1])

        # 3. Hard process safety interlocks
        p_lo, p_hi = self.safety.pressure_limits
        l_lo, l_hi = self.safety.level_limits
        t_lo, t_hi = self.safety.temp_alarm_c

        interlock_reason = None
        if not (p_lo <= pressure <= p_hi):
            interlock_reason = f"Pressure {pressure:.1f} outside interlock [{p_lo:.0f}, {p_hi:.0f}]"
        elif not (l_lo <= level <= l_hi):
            interlock_reason = f"Level {level:.1f} outside interlock [{l_lo:.0f}, {l_hi:.0f}]"
        elif not (t_lo <= temp_c <= t_hi):
            interlock_reason = f"Temperature {temp_c:.2f} C outside alarm [{t_lo:.1f}, {t_hi:.1f}]"

        if interlock_reason is not None:
            return MPCAdvisoryResult(
                status="HOLD",
                reason=interlock_reason,
                current_temp_c=temp_c,
                setpoint_c=self.safety.temp_setpoint_c,
                baseline_q10_c=[round(float(v), 3) for v in base_q[:, 0]],
                baseline_q50_c=[round(float(v), 3) for v in base_q[:, 1]],
                baseline_q90_c=[round(float(v), 3) for v in base_q[:, 2]],
                optimized_q10_c=[round(float(v), 3) for v in base_q[:, 0]],
                optimized_q50_c=[round(float(v), 3) for v in base_q[:, 1]],
                optimized_q90_c=[round(float(v), 3) for v in base_q[:, 2]],
                recommendation="HOLD — Hard safety interlock active; manual verification required",
                current_steam_valve=base_steam,
                current_liquid_valve=base_liquid,
                next_steam_valve=base_steam,
                next_liquid_valve=base_liquid,
                steam_delta_pct=0.0,
                liquid_delta_pct=0.0,
                fault_alert=fault_alert,
                buffer_fill=len(self.buffer),
                buffer_required=self.lookback,
            )

        # 4. Run receding-horizon multi-step MPC optimization
        base_q, opt_q, first_u = self._optimize_valve_plan(x_hist, base_liquid, base_steam)
        next_liquid, next_steam = float(first_u[0]), float(first_u[1])
        liq_pct = ((next_liquid - base_liquid) / max(base_liquid, 1e-6)) * 100.0
        stm_pct = ((next_steam - base_steam) / max(base_steam, 1e-6)) * 100.0

        # Deadband: ignore tiny numerical adjustments < 0.25%
        if abs(stm_pct) < 0.25 and abs(liq_pct) < 0.25:
            action = "HOLD VALVES — 30-min trajectory within target band"
            next_steam, next_liquid = base_steam, base_liquid
            stm_pct, liq_pct = 0.0, 0.0
            reason = f"t+10 forecast {base_q[-1, 1]:.2f} C near setpoint {self.safety.temp_setpoint_c:.2f} C"
        else:
            parts = []
            if abs(stm_pct) >= 0.25:
                parts.append(f"Steam {stm_pct:+.2f}% (-> {next_steam:.2f})")
            if abs(liq_pct) >= 0.25:
                parts.append(f"Liquid {liq_pct:+.2f}% (-> {next_liquid:.2f})")
            action = " | ".join(parts)
            reason = (
                f"30-min forecast {base_q[-1, 1]:.2f} C -> MPC target {opt_q[-1, 1]:.2f} C "
                f"(80% band [{opt_q[-1, 0]:.2f}, {opt_q[-1, 2]:.2f}] C)"
            )

        return MPCAdvisoryResult(
            status="ADVISORY",
            reason=reason,
            current_temp_c=temp_c,
            setpoint_c=self.safety.temp_setpoint_c,
            baseline_q10_c=[round(float(v), 3) for v in base_q[:, 0]],
            baseline_q50_c=[round(float(v), 3) for v in base_q[:, 1]],
            baseline_q90_c=[round(float(v), 3) for v in base_q[:, 2]],
            optimized_q10_c=[round(float(v), 3) for v in opt_q[:, 0]],
            optimized_q50_c=[round(float(v), 3) for v in opt_q[:, 1]],
            optimized_q90_c=[round(float(v), 3) for v in opt_q[:, 2]],
            recommendation=action,
            current_steam_valve=base_steam,
            current_liquid_valve=base_liquid,
            next_steam_valve=round(next_steam, 3),
            next_liquid_valve=round(next_liquid, 3),
            steam_delta_pct=round(stm_pct, 2),
            liquid_delta_pct=round(liq_pct, 2),
            fault_alert=fault_alert,
            buffer_fill=len(self.buffer),
            buffer_required=self.lookback,
        )
