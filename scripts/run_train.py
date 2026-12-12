"""Entrypoint to train and benchmark Persistence, Ridge, GRU, and PI-GRU on TEP."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin.train import main

if __name__ == "__main__":
    main()
