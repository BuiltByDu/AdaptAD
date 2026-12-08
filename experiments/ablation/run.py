"""Ablation: the main configuration with one module removed, or with the reactive loop replaced.

    no_renderer   no visual channel: no overview, no `render`, no score plot in the threshold phase
    no_reader     no `read_values`
    no_retriever  no `find_similar_segments`
    no_tsad       no traditional TSAD screener: no candidates and a zero initial score, so the agent searches the
                  series itself and its proposals are the detection (no scan phase: it needs screener hints)
    fixed         fixed workflow

    python -m experiments.ablation.run                         # all five variants
    python -m experiments.ablation.run --variant no_reader
    python -m experiments.ablation.tables

The full configuration is the main run (experiments.main).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from ours.config import INSPECTION_TOOLS

from ..common.runner import add_common_args, run
from ..main.run import CONFIG as FULL


def _without(tool: str):
    return replace(FULL, tools=tuple(t for t in INSPECTION_TOOLS if t != tool))


VARIANTS = {
    "no_renderer": _without("render"),
    "no_reader": _without("read_values"),
    "no_retriever": _without("find_similar_segments"),
    "no_tsad": replace(FULL, screener=False),
    "fixed": replace(FULL, workflow="fixed"),
}


def run_name(variant: str) -> str:
    return f"ablation-{variant}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", nargs="*", choices=list(VARIANTS), default=list(VARIANTS))
    add_common_args(ap)
    args = ap.parse_args()
    for v in args.variant:
        run(run_name(v), VARIANTS[v], args)


if __name__ == "__main__":
    main()
