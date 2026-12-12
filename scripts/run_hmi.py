"""Entrypoint to launch the Columna 4 Live SVG PFD SCADA Web HMI & Experiments Explorer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.web_hmi import main

if __name__ == "__main__":
    main()
