"""Entrypoint to benchmark EWMA + CUSUM fault detection across all 20 TEP fault modes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.fault_detection import main

if __name__ == "__main__":
    main()
