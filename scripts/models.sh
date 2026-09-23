#!/usr/bin/env bash
# Other VLM backbones (the DeepSeek row is the main run). Qwen is expected behind a local vLLM server
# (preset qwen3.8-27b -> http://127.0.0.1:8000/v1); another endpoint: --base-url ... --api-key ...
set -euo pipefail
cd "$(dirname "$0")/.."
for m in gpt-4o qwen3.8-27b; do
  python -m experiments.models.run --model "$m" "$@"
done
python -m experiments.models.tables
