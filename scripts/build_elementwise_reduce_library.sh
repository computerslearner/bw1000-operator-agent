#!/usr/bin/env bash
set -eu

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/runtime/elementwise_reduce/elementwise_reduce_fp16.so}"
mkdir -p "$(dirname "$out")"
hipcc -shared -fPIC -O3 "$root/scripts/elementwise_reduce_library.cpp" -o "$out"
printf '%s\n' "$out"
