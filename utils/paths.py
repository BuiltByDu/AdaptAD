"""Output locations shared by the experiments and the baselines."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("TSAD_OUTPUT", ROOT / "output"))
RESULTS = OUTPUT / "results"  # one directory per run
CACHE = OUTPUT / "cache"  # shared by all runs: screener scores (cache/vit4ts) and metrics (cache/eval)
