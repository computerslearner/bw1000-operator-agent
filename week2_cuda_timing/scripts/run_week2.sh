#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COURSE_ROOT="$(cd -- "$ROOT/.." && pwd)"
mkdir -p "$ROOT/results"
bash "$COURSE_ROOT/scripts/run_gpu.sh" "$ROOT/src/benchmark.py" \
  --block 256 \
  --sizes 1024 65536 1048576 \
  --warmup 10 \
  --repeats 50 \
  --groups 5 \
  --csv "$ROOT/results/raw_event_samples.csv" \
  --json "$ROOT/results/summary.json"
