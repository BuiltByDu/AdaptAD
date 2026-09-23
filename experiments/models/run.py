"""Different VLM backbones: the main configuration with another model.

    python -m experiments.models.run --model gpt-4o
    python -m experiments.models.run --model qwen3.8-27b            # served locally by vLLM (see utils/llm.py)
    python -m experiments.models.run --model <name> --base-url <url> --api-key <key>
    python -m experiments.models.tables

The DeepSeek-V4.1-Flash row is the main run (experiments.main).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from ..common.runner import add_common_args, run
from ..main.run import CONFIG

MODELS = ("gpt-4o", "qwen3.8-27b")


def run_name(model: str) -> str:
    return f"models-{model.replace('/', '_')}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    if not args.model:
        ap.error(f"--model is required, e.g. {', '.join(MODELS)}")
    run(run_name(args.model), replace(CONFIG, model=args.model), args)


if __name__ == "__main__":
    main()
