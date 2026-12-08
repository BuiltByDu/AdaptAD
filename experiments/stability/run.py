"""Stability: the main configuration repeated.

    python -m experiments.stability.run [--repeats 3]
    python -m experiments.stability.tables
"""

from __future__ import annotations

import argparse

from ..common.runner import add_common_args, run
from ..main.run import CONFIG

NAME = "stability"


def run_name(i: int) -> str:
    return f"{NAME}-r{i}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3)
    add_common_args(ap)
    args = ap.parse_args()
    if args.run:
        ap.error("--run is set by the experiment")
    for i in range(1, args.repeats + 1):
        run(run_name(i), CONFIG, args)


if __name__ == "__main__":
    main()
