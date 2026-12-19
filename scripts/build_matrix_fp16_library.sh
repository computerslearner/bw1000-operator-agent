#!/usr/bin/env bash
set -eu

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/runtime/matrix04/mixed_gemm_fp16.so}"
mkdir -p "$(dirname "$out")"
hipcc -shared -fPIC -O3 "$root/scripts/matrix_fp16_library.cpp" -lrocblas -o "$out"
printf '%s\n' "$out"
