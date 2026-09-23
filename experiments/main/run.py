"""Main experiment: AdaptAD (ViT4TS screener + agent) with DeepSeek-V4.1-Flash on the 147 TSB-AD-U files.

    python -m experiments.main.run [--data-root DIR] [--device cuda] [--resume]
    python -m experiments.main.tables

The run is named `main`; the ablation (full row) and the model comparison (DeepSeek row) reuse it.
"""

from __future__ import annotations

import argparse

from ours import AdaptADConfig

from ..common.config import DEFAULT_MODEL
from ..common.runner import add_common_args, run

NAME = "main"
CONFIG = AdaptADConfig(model=DEFAULT_MODEL)  # screener + scan phase + all three tools + threshold phase


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    run(NAME, CONFIG, ap.parse_args())


if __name__ == "__main__":
    main()
