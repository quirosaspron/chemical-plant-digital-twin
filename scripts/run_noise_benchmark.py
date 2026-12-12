"""Entrypoint to benchmark ESP32 hardware noise injection & Kalman+MAD signal conditioning."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.signal_processing import main

if __name__ == "__main__":
    main()
