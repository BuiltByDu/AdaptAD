#!/usr/bin/env bash
# Stability: the main configuration repeated (variance over runs, decision consistency).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.stability.run "$@"
python -m experiments.stability.tables
