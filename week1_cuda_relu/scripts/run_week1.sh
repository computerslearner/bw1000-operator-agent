#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COURSE_ROOT="$(cd -- "$ROOT/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
GPU_RUNNER="${GPU_RUNNER:-/disk2/hanlingkang/environment/bin/run-on-gpu.sh}"

mkdir -p "$ROOT/build" "$ROOT/results"
"$NVCC" -std=c++17 -O2 -arch=sm_120 \
  "$ROOT/src/relu_baseline.cu" -o "$ROOT/build/relu_baseline"

"$GPU_RUNNER" "$ROOT/build/relu_baseline" "$ROOT/results/baseline.json"

bash "$COURSE_ROOT/scripts/run_gpu.sh" "$ROOT/src/reference.py" \
  --device cuda --output "$ROOT/results/reference.json"

python3 "$ROOT/src/compare.py" \
  --reference "$ROOT/results/reference.json" \
  --baseline "$ROOT/results/baseline.json" \
  --output "$ROOT/results/correctness.json"
