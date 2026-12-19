#!/usr/bin/env bash
# Reproducible ten-operator, 100-shape BW1000 development window.
# The backend libraries are part of this candidate's source/runtime contract.
set -euo pipefail

ROOT="${HLK_PROJECT_ROOT:-$(pwd)}"
cd "$ROOT"
if [[ -f /srv/shaowenjie-storage/hlk/env/activate.sh ]]; then
  # shellcheck disable=SC1091
  source /srv/shaowenjie-storage/hlk/env/activate.sh
fi
: "${HLK_DEVICE_INDEX:?set HLK_DEVICE_INDEX to the selected runtime index}"
: "${HLK_DEVICE_PCI:?set HLK_DEVICE_PCI to the selected physical PCI address}"
export HIP_VISIBLE_DEVICES="$HLK_DEVICE_INDEX"
export HLK_MATRIX_FP16_FLAGS="${HLK_MATRIX_FP16_FLAGS:-0}"

export HLK_ELEMENTWISE_LIBRARY="${HLK_ELEMENTWISE_LIBRARY:-$ROOT/runtime/matrix04/elementwise_reduce_fp16.so}"
export HLK_ELEMENTWISE_REDUCE_LIBRARY="${HLK_ELEMENTWISE_REDUCE_LIBRARY:-$ROOT/runtime/matrix04/elementwise_reduce_fp16.so}"
export HLK_SOFTMAX_FP16_LIBRARY="${HLK_SOFTMAX_FP16_LIBRARY:-$ROOT/runtime/matrix04/elementwise_reduce_fp16.so}"
export HLK_MATRIX_FP16_LIBRARY="${HLK_MATRIX_FP16_LIBRARY:-$ROOT/runtime/matrix04/mixed_gemm_fp16.so}"
export HLK_MATRIX_FUSED_FP16_LIBRARY="${HLK_MATRIX_FUSED_FP16_LIBRARY:-$ROOT/runtime/matrix04/mixed_gemm_fused_fp16.so}"
export HLK_SMALL_MATMUL_LIBRARY="${HLK_SMALL_MATMUL_LIBRARY:-$ROOT/runtime/matrix04/small_matmul_fp16.so}"

for variable in HLK_ELEMENTWISE_LIBRARY HLK_ELEMENTWISE_REDUCE_LIBRARY HLK_SOFTMAX_FP16_LIBRARY \
               HLK_MATRIX_FP16_LIBRARY HLK_MATRIX_FUSED_FP16_LIBRARY HLK_SMALL_MATMUL_LIBRARY; do
  path="${!variable}"
  [[ -f "$path" ]] || { echo "missing required backend $variable=$path" >&2; exit 2; }
done

shape_spec="${HLK_SHAPE_SPEC:-configs/thesis_dev_v2_shapes.json}"
[[ -f "$shape_spec" ]] || { echo "missing shape spec $shape_spec" >&2; exit 2; }
candidate_bindings="${HLK_CANDIDATE_BINDINGS:-}"
if [[ -n "$candidate_bindings" && ! -f "$candidate_bindings" ]]; then
  echo "missing candidate binding table $candidate_bindings" >&2
  exit 2
fi
out="${HLK_FULL_WINDOW_OUT:-$ROOT/reports/full-window-bound-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
: > "$out/summary.tsv"
: > "$out/progress.log"

run_one() {
  local task="$1" source="$2" rc report candidate_id
  echo "START $task $(date -Is)" | tee -a "$out/progress.log"
  set +e
  if [[ -n "$candidate_bindings" ]]; then
    candidate_id=$(python - "$candidate_bindings" "$task" <<'PY'
import json, sys
table = json.loads(open(sys.argv[1], encoding="utf-8").read())
table = table.get("tasks", table)
task = sys.argv[2]
value = table.get(task)
if isinstance(value, dict):
    value = value.get("candidate_id")
if not isinstance(value, str) or len(value) != 64:
    raise SystemExit(f"missing 64-hex candidate_id for {task}")
print(value)
PY
    )
    python -m runner.evaluate --task "$task" --candidate-id "$candidate_id" --scope all --shape-spec "$shape_spec" >"$out/${task}.stdout" 2>&1
  else
    python -m runner.evaluate --task "$task" --candidate "$source" --scope all --shape-spec "$shape_spec" >"$out/${task}.stdout" 2>&1
  fi
  rc=$?
  set -e
  report=$(grep -o '/home/ubuntu/tmp/[^ ]*/report.json' "$out/${task}.stdout" | tail -1 || true)
  if [[ -n "$report" && -f "$report" ]]; then
    python - "$task" "$rc" "$report" <<'PY' >> "$out/summary.tsv"
import json, sys
key, rc, path = sys.argv[1:]
report = json.load(open(path))
print(key, rc, report.get('status'), report.get('compile', {}).get('status'),
      report.get('correctness', {}).get('status'), report.get('timing', {}).get('status'),
      len(report.get('timing', {}).get('shapes', [])), path, sep='\t')
PY
  else
    printf '%s\t%s\tNO_REPORT\t\t\t\t0\t\n' "$task" "$rc" >> "$out/summary.tsv"
  fi
  echo "DONE $task rc=$rc" | tee -a "$out/progress.log"
  [[ "$rc" -eq 0 ]] || return "$rc"
}

run_one add_relu_fp16_v1 kernels/hcu/add_relu_fp16.py
run_one silu_fp16_dev_v1 kernels/hcu/silu_fp16.py
run_one swiglu_fp16_v1 kernels/hcu/swiglu_fp16.py
run_one reduce_sum_v1 kernels/hcu/reduce_sum_fp16.py
run_one softmax_v1 kernels/hcu/softmax_fp16.py
run_one rmsnorm_v1 kernels/hcu/rmsnorm_fp16.py
run_one layernorm_compat_v1 kernels/hcu/layernorm_fp16.py
run_one residual_rmsnorm_v1 kernels/hcu/residual_rmsnorm_fp16.py
run_one matmul_v1 kernels/hcu/matmul_fp16.py
run_one matmul_bias_silu_v1 kernels/hcu/matmul_bias_silu_fp16.py
printf 'window_output=%s\n' "$out"
