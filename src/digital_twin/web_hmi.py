"""FastAPI Live SCADA PFD Web HMI & 3-Tier Experiments Explorer for Columna 4.

Serves:
  - GET  /                  : Single-page industrial dark SCADA HMI (SVG PFD + Experiments Explorer)
  - GET  /api/experiments   : Loads all verified JSON artifacts from artifacts/
  - GET  /api/state         : Advances one live step (Columna 4 Nominal / Fouled MESH Replay or Live ESP32 MQTT),
                              runs Kalman+MAD signal conditioning, runs the MESH-PINN Soft-Sensor
                              for unmeasured (x_D, x_B, 10-zone T(z)) + 80% CQR bands + safety interlocks
  - POST /api/control       : Toggle mode, Kalman filter, ESP32 noise, or inject PT100/pressure/drift faults
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from digital_twin.config import (
    DEFAULT_ARTIFACTS_DIR,
    PROJECT_ROOT,
    PT100_FAULT_SENTINEL,
)
from digital_twin.data import scaler_from_dict
from digital_twin.signal_processing import ChannelProfile, ScalarKalmanFilter
from digital_twin.soft_sensor import (
    AXIAL_TEMP_COLS,
    ESP32_INPUT_COLS,
    Columna4SoftSensorNet,
)
from digital_twin.telemetry import LiveMQTTTelemetrySource, SQLiteHistorian

STATIC_HTML = Path(__file__).resolve().parent / "static" / "hmi.html"
COLUMNA4_DATA_DIR = PROJECT_ROOT / "data" / "columna4"


class ControlCommand(BaseModel):
    action: str
    value: Any = None


class Columna4LiveEngine:
    """Stateful real-time engine backing the Columna 4 Web HMI."""

    def __init__(
        self,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
        data_dir: Path = COLUMNA4_DATA_DIR,
        broker: str = "localhost",
        port: int = 1883,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.data_dir = Path(data_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load Columna 4 Soft-Sensor (prefer Sim-to-Real adapted weights if available)
        meta_path = self.artifacts_dir / "columna4_soft_sensor.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Columna 4 soft-sensor metadata not found at {meta_path}. "
                "Run `python scripts/run_columna4_pipeline.py` first."
            )
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.lookback = int(self.meta["lookback_minutes"])
        self.x_scaler = scaler_from_dict(self.meta["scalers"]["x"])
        self.t_scaler = scaler_from_dict(self.meta["scalers"]["t_profile"])
        self.cqr_xd = float(self.meta["cqr_offsets_wt_frac"]["pinn_x_D"])
        self.cqr_xb = float(self.meta["cqr_offsets_wt_frac"]["pinn_x_B"])

        self.pinn_model = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(self.device)
        self.pinn_model.load_state_dict(
            torch.load(self.artifacts_dir / "columna4_pinn_soft_sensor.pt", map_location=self.device, weights_only=True)
        )
        self.pinn_model.eval()

        adapted_path = self.artifacts_dir / "columna4_adapted_soft_sensor.pt"
        self.adapted_model = Columna4SoftSensorNet(n_inputs=len(ESP32_INPUT_COLS)).to(self.device)
        if adapted_path.exists():
            self.adapted_model.load_state_dict(
                torch.load(adapted_path, map_location=self.device, weights_only=True)
            )
        else:
            self.adapted_model.load_state_dict(self.pinn_model.state_dict())
        self.adapted_model.eval()

        # Load replay trajectories (nominal + fouled real-plant mismatch)
        self.nom_df = pd.read_csv(self.data_dir / "columna4_methanol_water_nominal.csv")
        self.fouled_df = pd.read_csv(self.data_dir / "columna4_methanol_water_fouled.csv")
        nom_last_run = self.nom_df["run_id"].drop_duplicates().iloc[-1]
        fl_last_run = self.fouled_df["run_id"].drop_duplicates().iloc[-1]
        self.nom_run = self.nom_df[self.nom_df["run_id"] == nom_last_run].reset_index(drop=True)
        self.fouled_run = self.fouled_df[self.fouled_df["run_id"] == fl_last_run].reset_index(drop=True)

        # Live ESP32 MQTT source (lazy-started only when switched to mqtt mode)
        self.mqtt_source = LiveMQTTTelemetrySource(
            broker_host=broker, broker_port=port, historian=SQLiteHistorian()
        )
        self._mqtt_started = False

        # Kalman + MAD channel filters for Columna 4 ESP32 sensors
        self._profiles = {
            "T_top_c": ChannelProfile("T_top_c", 20.0, 140.0, 2.5, kalman_q=0.05, kalman_r=0.08),
            "T_bottom_c": ChannelProfile("T_bottom_c", 20.0, 150.0, 2.5, kalman_q=0.05, kalman_r=0.08),
            "pressure_psig": ChannelProfile("pressure_psig", 0.0, 20.0, 0.4, kalman_q=0.005, kalman_r=0.015),
            "tank_level_pct": ChannelProfile(
                "tank_level_pct", 1.0, 100.0, 5.0, kalman_q=0.25, kalman_r=1.5, reject_zero_dropout=True
            ),
            "feed_flow_lpm": ChannelProfile("feed_flow_lpm", 0.0, 100.0, 4.0, kalman_q=0.15, kalman_r=0.45),
        }
        self._filters = {k: ScalarKalmanFilter(p) for k, p in self._profiles.items()}

        # Runtime state
        self.mode = "nominal"  # "nominal" | "fouled" | "mqtt"
        self.kalman_enabled = True
        self.noise_enabled = False
        self.paused = False
        self._idx = 0
        self._rng = np.random.default_rng(7)
        self._buffer: deque[dict[str, float]] = deque(maxlen=self.lookback)
        self._history: deque[dict[str, Any]] = deque(maxlen=60)
        self._events: deque[dict[str, str]] = deque(maxlen=30)

        self._inject_pt100 = False
        self._inject_pressure = False
        self._drift_c = 0.0
        self._last_payload: dict[str, Any] | None = None

        self._add_event("INFO", "Columna 4 Digital Twin HMI initialized (Methanol-Water MESH-PINN ready).")
        # Pre-warm 14 samples so the HMI shows live soft-sensor predictions immediately on load
        for _ in range(self.lookback - 1):
            self.step(record_history=False)

    def _add_event(self, level: str, msg: str) -> None:
        self._events.appendleft({
            "time": time.strftime("%H:%M:%S"),
            "level": level,
            "msg": msg,
        })

    def reset_buffers(self) -> None:
        self._buffer.clear()
        self._history.clear()
        for f in self._filters.values():
            f.reset()
        self._inject_pt100 = False
        self._inject_pressure = False
        self._drift_c = 0.0

    def handle_control(self, cmd: ControlCommand) -> dict[str, Any]:
        act = cmd.action
        if act == "set_mode" and cmd.value in ("nominal", "fouled", "mqtt"):
            self.mode = cmd.value
            if self.mode == "mqtt" and not self._mqtt_started:
                self.mqtt_source.start()
                self._mqtt_started = True
            self.reset_buffers()
            self._idx = 0
            self._add_event("INFO", f"Switched telemetry mode -> {self.mode.upper()}")
            if self.mode != "mqtt":
                for _ in range(self.lookback - 1):
                    self.step(record_history=False)
        elif act == "toggle_kalman":
            self.kalman_enabled = not self.kalman_enabled
            for f in self._filters.values():
                f.reset()
            self._add_event("INFO", f"Kalman + MAD signal conditioning -> {'ON' if self.kalman_enabled else 'OFF'}")
        elif act == "toggle_noise":
            self.noise_enabled = not self.noise_enabled
            self._add_event("WARN", f"Simulated ESP32 hardware noise -> {'ON' if self.noise_enabled else 'OFF'}")
        elif act == "toggle_pause":
            self.paused = not self.paused
            self._add_event("INFO", f"Live stream -> {'PAUSED' if self.paused else 'RUNNING'}")
        elif act == "inject_pt100":
            self._inject_pt100 = True
            self._add_event("FAULT", "Injected PT100 MAX31865 fault sentinel (-999.0 C)")
        elif act == "inject_pressure":
            self._inject_pressure = True
            self._add_event("WARN", "Injected high-pressure interlock spike (4.20 psig)")
        elif act == "inject_drift":
            self._drift_c = round(self._drift_c + 1.5, 2)
            self._add_event("WARN", f"Injected dome thermal upset ({self._drift_c:+.1f} C)")
        elif act == "reset":
            self.reset_buffers()
            self._add_event("INFO", "Cleared all faults & reset rolling buffers.")
            if self.mode != "mqtt":
                for _ in range(self.lookback - 1):
                    self.step(record_history=False)
        return {"ok": True, "mode": self.mode, "kalman": self.kalman_enabled, "noise": self.noise_enabled, "paused": self.paused}

    def _next_raw_sample(self) -> tuple[dict[str, float], dict[str, float] | None, str]:
        if self.mode == "mqtt":
            frame = self.mqtt_source.next_frame()
            r = frame.row
            raw = {
                "T_top_c": float(r["stripper_temp"]),
                "T_bottom_c": 102.8,
                "pressure_psig": float(r["stripper_pressure"]) if r["stripper_pressure"] < 50 else 1.35,
                "tank_level_pct": float(np.clip(r["stripper_level"], 0.0, 100.0)),
                "feed_flow_lpm": float(r["sep_underflow"]),
                "reboiler_duty_kw": 475.0,
                "reflux_ratio": 1.0,
            }
            return raw, None, frame.note

        df = self.nom_run if self.mode == "nominal" else self.fouled_run
        rec = df.iloc[self._idx]
        self._idx = (self._idx + 1) % len(df)

        raw = {col: float(rec[col]) for col in ESP32_INPUT_COLS}
        truth = {
            "x_D_wt": float(rec["x_D_wt"]) * 100.0,
            "x_B_wt": float(rec["x_B_wt"]) * 100.0,
            "axial_T": [round(float(rec[c]), 2) for c in AXIAL_TEMP_COLS],
        }
        note = "Columna 4 Blueprint MESH" if self.mode == "nominal" else "Fouled Plant (18% fouling + 28 kW heat loss)"
        return raw, truth, note

    def step(self, record_history: bool = True) -> dict[str, Any]:
        if self.paused and self._last_payload is not None and record_history:
            return self._last_payload

        raw, truth, source_note = self._next_raw_sample()

        # Apply optional ESP32 hardware noise (including JSN-SR04T 0.0 dropouts)
        if self.mode != "mqtt" and self.noise_enabled:
            raw["T_top_c"] += float(self._rng.normal(0.0, 0.18))
            raw["T_bottom_c"] += float(self._rng.normal(0.0, 0.18))
            raw["pressure_psig"] = max(0.1, raw["pressure_psig"] + float(self._rng.normal(0.0, 0.05)))
            raw["feed_flow_lpm"] = max(0.0, raw["feed_flow_lpm"] + float(self._rng.normal(0.0, 0.45)))
            if self._rng.random() < 0.12:
                raw["tank_level_pct"] = 0.0
            elif self._rng.random() < 0.04:
                raw["tank_level_pct"] = float(np.clip(raw["tank_level_pct"] + self._rng.choice([-20.0, 22.0]), 0.0, 100.0))
            else:
                raw["tank_level_pct"] = float(np.clip(raw["tank_level_pct"] + self._rng.normal(0.0, 0.9), 0.0, 100.0))

        # Apply injected operator test faults
        raw["T_top_c"] += self._drift_c
        if self._inject_pt100:
            raw["T_top_c"] = PT100_FAULT_SENTINEL
            self._inject_pt100 = False
        if self._inject_pressure:
            raw["pressure_psig"] = 4.20
            self._inject_pressure = False

        # Kalman + MAD signal conditioning
        used = dict(raw)
        health: dict[str, dict[str, Any]] = {}
        now_ts = time.time()
        for col, filt in self._filters.items():
            rv = raw[col]
            if col == "T_top_c" and rv <= PT100_FAULT_SENTINEL + 1.0:
                health[col] = {"status": "FAULT", "raw": round(rv, 2), "filt": round(rv, 2), "rejected": filt.rejected_count + 1}
                continue
            if self.kalman_enabled:
                fv, rej = filt.update(rv, now_ts=now_ts)
                used[col] = fv
                health[col] = {
                    "status": "DEGRADED" if rej else "OK",
                    "raw": round(rv, 2),
                    "filt": round(fv, 2),
                    "rejected": filt.rejected_count,
                }
            else:
                health[col] = {"status": "RAW", "raw": round(rv, 2), "filt": round(rv, 2), "rejected": 0}

        # Hard safety interlock evaluation
        status = "ADVISORY"
        reason = "All ESP32 nodes & process interlocks nominal."
        advisory = "HOLD DUTY & REFLUX — Product purity within commercial spec (80 wt% MeOH)"

        if used["T_top_c"] <= PT100_FAULT_SENTINEL + 1.0:
            status = "FAULT"
            reason = "PT100 RTD fault sentinel (-999 C) detected on dome sensor; soft-sensor & advisory halted."
            advisory = "HOLD — Inspect MAX31865 / PT100 3-wire RTD connection"
        elif used["pressure_psig"] > 3.2 or used["pressure_psig"] < 0.4:
            status = "HOLD"
            reason = f"Dome pressure {used['pressure_psig']:.2f} psig outside safe operating interlock [0.40, 3.20] psig."
            advisory = "HOLD — Check overhead condenser cooling water & pressure relief valve"
        elif used["tank_level_pct"] > 90.0 or used["tank_level_pct"] < 10.0:
            status = "HOLD"
            reason = f"Receiver tank level {used['tank_level_pct']:.1f}% outside bounds [10%, 90%]."
            advisory = "HOLD — Verify distillate transfer pump & receiver tank switchover"

        if status != "FAULT":
            self._buffer.append(used)

        # Soft-sensor inference (unmeasured x_D, x_B, 10-zone axial temperature profile)
        soft_sensor: dict[str, Any] = {
            "ready": False,
            "x_D_wt": None,
            "x_D_lo": None,
            "x_D_hi": None,
            "x_B_wt": None,
            "x_B_lo": None,
            "x_B_hi": None,
            "axial_T": [71.5 + i * 3.4 for i in range(10)],
        }

        if len(self._buffer) == self.lookback and status != "FAULT":
            mat = np.array([[r[c] for c in ESP32_INPUT_COLS] for r in self._buffer], dtype=np.float32)
            x_sc = self.x_scaler.transform(mat).astype(np.float32)
            net = self.adapted_model if self.mode == "fouled" else self.pinn_model
            with torch.no_grad():
                out = net(torch.from_numpy(x_sc).unsqueeze(0).to(self.device))
            xd_q = out["x_D"][0].cpu().numpy()
            xb_q = out["x_B"][0].cpu().numpy()
            t_prof = self.t_scaler.inverse_transform(out["T_profile_scaled"].cpu().numpy())[0]

            xd_med = float(xd_q[1] * 100.0)
            xb_med = float(xb_q[1] * 100.0)
            soft_sensor = {
                "ready": True,
                "model_active": "Sim2Real Adapted MESH-PINN" if self.mode == "fouled" else "Columna 4 MESH-PINN",
                "x_D_wt": round(xd_med, 2),
                "x_D_lo": round(max(0.0, float((xd_q[0] - self.cqr_xd) * 100.0)), 2),
                "x_D_hi": round(min(100.0, float((xd_q[2] + self.cqr_xd) * 100.0)), 2),
                "x_B_wt": round(xb_med, 2),
                "x_B_lo": round(max(0.0, float((xb_q[0] - self.cqr_xb) * 100.0)), 2),
                "x_B_hi": round(min(100.0, float((xb_q[2] + self.cqr_xb) * 100.0)), 2),
                "axial_T": [round(float(v), 2) for v in t_prof],
            }

            if status == "ADVISORY":
                if xd_med < 78.5:
                    advisory = f"ADVISORY: Increase Reflux Ratio (+3%) or reduce Thermal-Oil Duty (-2%) -> recover x_D ({xd_med:.1f}% -> 80%)"
                    reason = f"Soft-sensor distillate purity ({xd_med:.2f} wt%) drifting below 80 wt% commercial spec."
                elif xb_med > 2.2:
                    advisory = f"ADVISORY: Increase Thermal-Oil Reboiler Duty (+2.5%) -> strip bottoms MeOH ({xb_med:.2f}% -> <2%)"
                    reason = f"Soft-sensor bottoms loss ({xb_med:.2f} wt%) exceeding 2.0 wt% environmental/yield limit."

        ts_str = time.strftime("%H:%M:%S")
        if record_history and status != "FAULT":
            self._history.append({
                "t": ts_str,
                "T_top": round(used["T_top_c"], 2),
                "T_bot": round(used["T_bottom_c"], 2),
                "x_D": soft_sensor["x_D_wt"],
                "x_D_lo": soft_sensor["x_D_lo"],
                "x_D_hi": soft_sensor["x_D_hi"],
                "x_D_true": round(truth["x_D_wt"], 2) if truth else None,
            })

        payload = {
            "timestamp": ts_str,
            "mode": self.mode,
            "source_note": source_note,
            "kalman_enabled": self.kalman_enabled,
            "noise_enabled": self.noise_enabled,
            "paused": self.paused,
            "status": status,
            "reason": reason,
            "advisory": advisory,
            "sensors": {k: round(v, 3) for k, v in used.items()},
            "health": health,
            "soft_sensor": soft_sensor,
            "truth": truth,
            "history": list(self._history),
            "events": list(self._events),
        }
        self._last_payload = payload
        return payload


def load_all_experiments(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> dict[str, Any]:
    files = {
        "tep_v1_ablation": "metadata.json",
        "tep_multistep_cqr": "multistep_metadata.json",
        "tep_20_faults": "fault_benchmark.json",
        "esp32_noise": "noise_benchmark.json",
        "columna4_soft_sensor": "columna4_soft_sensor.json",
        "columna4_commissioning": "commissioning_benchmark.json",
        "tum_real_plant": "tum_real_plant_benchmark.json",
        "tum_mesh_pinn": "tum_mesh_pinn_ablation.json",
    }
    loaded: dict[str, Any] = {}
    for key, fname in files.items():
        p = artifacts_dir / fname
        if p.exists():
            loaded[key] = json.loads(p.read_text(encoding="utf-8"))
    return loaded


def create_app(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    broker: str = "localhost",
    port: int = 1883,
) -> FastAPI:
    app = FastAPI(title="Columna 4 Digital Twin SCADA HMI")
    engine = Columna4LiveEngine(artifacts_dir=artifacts_dir, broker=broker, port=port)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def get_state() -> JSONResponse:
        return JSONResponse(engine.step(record_history=True))

    @app.post("/api/control")
    def post_control(cmd: ControlCommand) -> JSONResponse:
        return JSONResponse(engine.handle_control(cmd))

    @app.get("/api/experiments")
    def get_experiments() -> JSONResponse:
        return JSONResponse(load_all_experiments(artifacts_dir))

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Launch Columna 4 Live SCADA PFD Web HMI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--mqtt-broker", default="localhost")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    args = parser.parse_args()

    app = create_app(broker=args.mqtt_broker, port=args.mqtt_port)
    print(f"\nColumna 4 Digital Twin Web HMI running at http://{args.host}:{args.port}\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
