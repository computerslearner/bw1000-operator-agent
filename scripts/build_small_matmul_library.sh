#!/usr/bin/env bash
set -eu

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/runtime/small_matmul/small_matmul_fp16.so}"
mkdir -p "$(dirname "$out")"
hipcc -shared -fPIC -O3 "$root/scripts/small_matmul_library.cpp" -o "$out"
printf '%s\n' "$out"
