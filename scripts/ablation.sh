#!/usr/bin/env bash
# Ablation: remove the renderer, the reader, the retriever or the TSAD screener, or use the fixed workflow
# (the full row is the main run).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.ablation.run "$@"
python -m experiments.ablation.tables
