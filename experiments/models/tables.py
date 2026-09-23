"""Model comparison table -> output/results/tables/models.{csv,md}.

    python -m experiments.models.tables
"""

from __future__ import annotations

import pandas as pd

from ..common.tables import harness_row, load_run, save
from ..main.run import CONFIG, NAME as MAIN
from .run import MODELS, run_name


def main() -> None:
    runs = {CONFIG.model: MAIN, **{m: run_name(m) for m in MODELS}}
    rows = {m: harness_row(df) for m, name in runs.items() if (df := load_run(name)) is not None}
    if not rows:
        raise SystemExit("no model run yet")
    save("models", pd.DataFrame(rows).T, "AdaptAD with different VLMs")


if __name__ == "__main__":
    main()
