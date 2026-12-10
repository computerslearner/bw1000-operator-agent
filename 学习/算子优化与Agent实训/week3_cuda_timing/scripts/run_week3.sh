#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-$ROOT/results}"
GPU_PYTHON="${OPLAB_GPU_PYTHON:-/disk2/hanlingkang/environment/bin/python-gpu}"
export TORCH_EXTENSIONS_DIR="$ROOT/temp/torch_extensions"
mkdir -p "$OUTPUT_DIR"

exec "$GPU_PYTHON" "$ROOT/src/benchmark.py" \
  --block 256 \
  --sizes 1024 65536 1048576 \
  --warmup 10 --repeats 50 --groups 5 \
  --csv "$OUTPUT_DIR/raw_event_samples.csv" \
  --json "$OUTPUT_DIR/summary.json"
