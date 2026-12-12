"""Central configuration, feature contracts, MQTT schema, and safety interlocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project root resolution (works from repo root or scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEP_CSV = PROJECT_ROOT / "TEP" / "stripper_data.csv"
DEFAULT_TEP_FAULTY_CSV = PROJECT_ROOT / "TEP" / "stripper_faulty_test.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "planta_destilacion.db"
LEGACY_ESP32_DB_PATH = PROJECT_ROOT / "esp32 code" / "planta_destilacion.db"

# Ordered feature contract shared by training, inference, and telemetry ingestion.
# Index 0 is the target (stripper_temp); indices 6-7 are the manipulated valves.
FEATURE_COLUMNS: tuple[str, ...] = (
    "stripper_temp",
    "stripper_pressure",
    "stripper_level",
    "sep_underflow",
    "stripper_underflow",
    "stripper_steam_flow",
    "stripper_liquid_valve",
    "stripper_steam_valve",
)
ACTUATOR_COLUMNS: tuple[str, ...] = (
    "stripper_liquid_valve",
    "stripper_steam_valve",
)
ACTUATOR_INDICES: tuple[int, int] = (6, 7)
TARGET_COLUMN = "stripper_temp"
TEP_SAMPLE_MINUTES = 3

# PT100 MAX31865 fault sentinel emitted by esp32 code/temp/temp.ino
PT100_FAULT_SENTINEL = -999.0

# Canonical MQTT topics emitted by the ESP32 Column 4 sensor nodes
CANONICAL_MQTT_TOPICS: dict[str, str] = {
    "column4/temperature": "temperature_c",
    "column4/pressure": "pressure_psi",
    "column4/level": "level_cm",
    "column4/feed_flow": "feed_flow_lpm",
}

# Backwards-compatible aliases from earlier ESP32 sketches so already-flashed nodes work
LEGACY_MQTT_TOPIC_ALIASES: dict[str, str] = {
    "columna4/temperatura": "temperature_c",
    "column4/feed/flow": "feed_flow_lpm",
    "Tank1/pressure": "pressure_psi",
    "Tank1/tank_level": "level_cm",
}

ALL_MQTT_TOPICS: dict[str, str] = {
    **LEGACY_MQTT_TOPIC_ALIASES,
    **CANONICAL_MQTT_TOPICS,
}


@dataclass(frozen=True)
class SafetyLimits:
    """Hard safety interlock bounds. Recommendations are halted if any bound is violated."""

    temp_setpoint_c: float = 65.80
    temp_target_band_c: tuple[float, float] = (65.2, 66.4)
    temp_alarm_c: tuple[float, float] = (63.5, 68.0)
    pressure_limits: tuple[float, float] = (3065.0, 3140.0)
    level_limits: tuple[float, float] = (44.0, 56.0)
    steam_valve_bounds: tuple[float, float] = (35.0, 62.0)
    liquid_valve_bounds: tuple[float, float] = (35.0, 60.0)
    max_valve_step_frac: float = 0.03  # bounded +/- 3% advisory change per step
    max_sensor_age_sec: float = 30.0


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and split configuration for multi-step TEP training."""

    csv_path: Path = DEFAULT_TEP_CSV
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    lookback: int = 20
    horizon_samples: int = 10  # 10 samples x 3 min = 30 min ahead
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90)
    conformal_alpha: float = 0.20  # 80% calibrated prediction intervals
    seed: int = 7
    train_runs: int = 350
    val_runs: int = 75
    # Remaining 75 runs are held out for test evaluation & live TUI replay
    batch_size: int = 512
    epochs: int = 25
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-5
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.10
    features: tuple[str, ...] = field(default_factory=lambda: FEATURE_COLUMNS)
    actuators: tuple[str, ...] = field(default_factory=lambda: ACTUATOR_COLUMNS)
    target: str = TARGET_COLUMN
