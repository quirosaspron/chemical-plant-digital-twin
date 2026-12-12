"""Dual-mode telemetry ingestion (Live ESP32 MQTT + TEP Replay) and SQLite historian."""

from __future__ import annotations

import argparse
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from digital_twin.config import (
    ALL_MQTT_TOPICS,
    DEFAULT_DB_PATH,
    DEFAULT_TEP_CSV,
    PT100_FAULT_SENTINEL,
)
from digital_twin.data import load_stripper_dataframe


@dataclass
class SensorFrame:
    """Synchronized snapshot of Column 4 / TEP stripper telemetry."""

    timestamp: str
    source: str  # "TEP_REPLAY" | "LIVE_MQTT"
    step_index: int
    run_id: float | None
    row: dict[str, float]
    connected: bool = True
    note: str = ""


class SQLiteHistorian:
    """Lightweight SQLite time-series logger compatible with the original planta_destilacion.db."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lecturas_sensores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    sensor_topic TEXT NOT NULL,
                    valor REAL NOT NULL
                )
                """
            )
            conn.commit()

    def log_reading(self, topic: str, value: float, timestamp: str | None = None) -> None:
        ts = timestamp or time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO lecturas_sensores (timestamp, sensor_topic, valor) VALUES (?, ?, ?)",
                (ts, topic, float(value)),
            )
            conn.commit()

    def log_frame(self, frame: SensorFrame) -> None:
        ts = frame.timestamp
        r = frame.row
        records = [
            (ts, "column4/temperature", float(r["stripper_temp"])),
            (ts, "column4/pressure", float(r["stripper_pressure"])),
            (ts, "column4/level", float(r["stripper_level"])),
            (ts, "column4/feed_flow", float(r["sep_underflow"])),
        ]
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT INTO lecturas_sensores (timestamp, sensor_topic, valor) VALUES (?, ?, ?)",
                records,
            )
            conn.commit()


class TEPReplaySource:
    """Streams held-out TEP stripper trajectories step-by-step for hardware-free demos."""

    def __init__(
        self,
        csv_path: Path = DEFAULT_TEP_CSV,
        run_id: float | None = None,
        historian: SQLiteHistorian | None = None,
    ) -> None:
        df = load_stripper_dataframe(csv_path)
        available_runs = df["simulationRun"].drop_duplicates().to_list()
        self.run_id = float(run_id) if run_id is not None else float(available_runs[-1])
        self._run_df: pd.DataFrame = (
            df[df["simulationRun"] == self.run_id].reset_index(drop=True)
        )
        if self._run_df.empty:
            self.run_id = float(available_runs[-1])
            self._run_df = df[df["simulationRun"] == self.run_id].reset_index(drop=True)
        self._idx = 0
        self.historian = historian
        self._inject_pt100_fault = False
        self._inject_pressure_spike = False
        self._inject_temp_drift = 0.0

    def trigger_pt100_fault(self) -> None:
        self._inject_pt100_fault = True

    def trigger_pressure_spike(self) -> None:
        self._inject_pressure_spike = True

    def adjust_temp_drift(self, delta_c: float) -> None:
        self._inject_temp_drift = round(self._inject_temp_drift + delta_c, 2)

    def clear_faults(self) -> None:
        self._inject_pt100_fault = False
        self._inject_pressure_spike = False
        self._inject_temp_drift = 0.0

    def next_frame(self) -> SensorFrame:
        rec = self._run_df.iloc[self._idx]
        self._idx = (self._idx + 1) % len(self._run_df)

        row = {
            "stripper_temp": float(rec["stripper_temp"]) + self._inject_temp_drift,
            "stripper_pressure": float(rec["stripper_pressure"]),
            "stripper_level": float(rec["stripper_level"]),
            "sep_underflow": float(rec["sep_underflow"]),
            "stripper_underflow": float(rec["stripper_underflow"]),
            "stripper_steam_flow": float(rec["stripper_steam_flow"]),
            "stripper_liquid_valve": float(rec["stripper_liquid_valve"]),
            "stripper_steam_valve": float(rec["stripper_steam_valve"]),
        }

        notes: list[str] = []
        if self._inject_pt100_fault:
            row["stripper_temp"] = PT100_FAULT_SENTINEL
            self._inject_pt100_fault = False
            notes.append("Injected PT100 -999 C fault")
        if self._inject_pressure_spike:
            row["stripper_pressure"] = 3165.0
            self._inject_pressure_spike = False
            notes.append("Injected high-pressure interlock test")
        if self._inject_temp_drift != 0.0:
            notes.append(f"Temp drift offset {self._inject_temp_drift:+.2f} C")

        frame = SensorFrame(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            source="TEP_REPLAY",
            step_index=self._idx,
            run_id=self.run_id,
            row=row,
            connected=True,
            note="; ".join(notes),
        )
        if self.historian is not None:
            self.historian.log_frame(frame)
        return frame


class LiveMQTTTelemetrySource:
    """Subscribes to ESP32 Column 4 MQTT topics and feeds synchronized SensorFrames.

    Accepts both canonical (`column4/*`) and legacy (`columna4/*`, `Tank1/*`) topics.
    Uninstrumented actuator/flow fields default to nominal TEP operating baselines
    until PLC/historian tags are wired during plant commissioning.
    """

    NOMINAL_DEFAULTS: dict[str, float] = {
        "stripper_temp": 65.80,
        "stripper_pressure": 3102.2,
        "stripper_level": 50.0,
        "sep_underflow": 25.16,
        "stripper_underflow": 22.95,
        "stripper_steam_flow": 232.16,
        "stripper_liquid_valve": 46.53,
        "stripper_steam_valve": 47.96,
    }

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        historian: SQLiteHistorian | None = None,
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.historian = historian or SQLiteHistorian()

        self._lock = threading.Lock()
        self._latest_sensors: dict[str, float] = {}
        self._last_rx_time: dict[str, float] = {}
        self._connected = False
        self._error_msg = ""
        self._step = 0
        self._client: Any = None

    def start(self) -> None:
        import paho.mqtt.client as mqtt

        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="DigitalTwin_Console")
        except AttributeError:
            client = mqtt.Client(client_id="DigitalTwin_Console")

        def on_connect(cli: Any, userdata: Any, flags: Any, rc: Any, *args: Any) -> None:
            self._connected = True
            self._error_msg = ""
            for topic in ALL_MQTT_TOPICS:
                cli.subscribe(topic)

        def on_disconnect(cli: Any, userdata: Any, *args: Any) -> None:
            self._connected = False

        def on_message(cli: Any, userdata: Any, msg: Any) -> None:
            field_name = ALL_MQTT_TOPICS.get(msg.topic)
            if field_name is None:
                return
            try:
                value = float(msg.payload.decode("utf-8").strip())
            except ValueError:
                return
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                self._latest_sensors[field_name] = value
                self._last_rx_time[field_name] = time.time()
            self.historian.log_reading(msg.topic, value, ts)

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        self._client = client

        try:
            client.connect_async(self.broker_host, self.broker_port, keepalive=60)
            client.loop_start()
        except Exception as exc:
            self._connected = False
            self._error_msg = str(exc)

    def stop(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass

    def next_frame(self) -> SensorFrame:
        self._step += 1
        with self._lock:
            sensors = dict(self._latest_sensors)
            rx_count = len(sensors)

        row = dict(self.NOMINAL_DEFAULTS)
        if "temperature_c" in sensors:
            row["stripper_temp"] = sensors["temperature_c"]
        if "pressure_psi" in sensors:
            row["stripper_pressure"] = sensors["pressure_psi"]
        if "level_cm" in sensors:
            row["stripper_level"] = sensors["level_cm"]
        if "feed_flow_lpm" in sensors:
            row["sep_underflow"] = sensors["feed_flow_lpm"]

        if not self._connected:
            note = self._error_msg or f"Waiting for MQTT broker {self.broker_host}:{self.broker_port}"
        elif rx_count == 0:
            note = "Broker connected; waiting for ESP32 sensor packets on column4/#"
        else:
            note = f"Live ESP32 packets active ({rx_count}/4 channels received)"

        return SensorFrame(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            source="LIVE_MQTT",
            step_index=self._step,
            run_id=None,
            row=row,
            connected=self._connected,
            note=note,
        )


def main() -> None:
    """Run standalone MQTT -> SQLite historian CLI."""
    parser = argparse.ArgumentParser(description="Column 4 MQTT-to-SQLite Telemetry Historian")
    parser.add_argument("--broker", default="localhost", help="MQTT broker host")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path")
    args = parser.parse_args()

    historian = SQLiteHistorian(args.db)
    source = LiveMQTTTelemetrySource(args.broker, args.port, historian)
    print(f"Starting Column 4 Historian -> broker={args.broker}:{args.port} | db={args.db}")
    print(f"Subscribed topics: {', '.join(sorted(ALL_MQTT_TOPICS))}")
    source.start()
    try:
        while True:
            time.sleep(2.0)
            frame = source.next_frame()
            print(
                f"[{frame.timestamp}] connected={frame.connected} | "
                f"T={frame.row['stripper_temp']:.2f}C | P={frame.row['stripper_pressure']:.1f} | "
                f"L={frame.row['stripper_level']:.1f} | F={frame.row['sep_underflow']:.2f} | {frame.note}"
            )
    except KeyboardInterrupt:
        print("\nStopping historian...")
        source.stop()


if __name__ == "__main__":
    main()
