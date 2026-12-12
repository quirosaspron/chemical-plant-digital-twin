"""Entrypoint to validate the Digital Twin on REAL TUM Continuous Distillation Plant data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.tum_benchmark import main

if __name__ == "__main__":
    main()
