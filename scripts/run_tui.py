"""Entrypoint to launch the Column 4 Digital Twin Textual Operator Console."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.tui import main

if __name__ == "__main__":
    main()
