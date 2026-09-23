"""Ablation table -> output/results/tables/ablation.{csv,md}.

    python -m experiments.ablation.tables
"""

from __future__ import annotations

import pandas as pd

from ..common.tables import harness_row, load_run, save
from ..main.run import NAME as MAIN
from .run import VARIANTS, run_name

COLS = ["files", "VUS-PR", "F1-max", "in tok/file (k)", "out tok/file (k)"]


def main() -> None:
    runs = {"full": MAIN, **{v: run_name(v) for v in VARIANTS}}
    rows = {v: harness_row(df) for v, name in runs.items() if (df := load_run(name)) is not None}
    if not rows:
        raise SystemExit("no ablation run yet")
    save("ablation", pd.DataFrame(rows).T[COLS], "Ablation")


if __name__ == "__main__":
    main()
