#!/usr/bin/env bash
# Main experiment: AdaptAD (ViT4TS screener + DeepSeek-V4.1-Flash) on the 147 TSB-AD-U files, its tables and
# the CD diagram. Extra arguments go to the runner, e.g. --data-root /path/to/TSB-AD-U --device cuda --resume
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.main.run "$@"
python -m experiments.main.tables
python -m src_figure.build
