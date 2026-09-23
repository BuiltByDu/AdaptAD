#!/usr/bin/env bash
# Baselines, then the main tables and the CD diagram: the TSB-AD detectors rerun locally, and the LLM / VLM baselines (clone the
# upstream repositories first, see baseline/common.py).
# Extra arguments go to the LLM / VLM baselines, e.g. --model deepseek-flash --data-root /path/to/TSB-AD-U
set -euo pipefail
cd "$(dirname "$0")/.."
python -m baseline.tsb_ad.run        # data directory: data/TSB-AD-U or $TSAD_DATA_ROOT
python -m baseline.llmtsad "$@"
python -m baseline.llmad "$@"
python -m baseline.vta "$@"
python -m baseline.vlm4ts.run "$@"
python -m experiments.main.tables    # needs the main run (scripts/main.sh)
python -m src_figure.build
