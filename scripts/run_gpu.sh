#!/usr/bin/env bash
set -euo pipefail
COURSE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$COURSE_ROOT"
if [[ -f "$COURSE_ROOT/configs/gpu.env" ]]; then
  source "$COURSE_ROOT/configs/gpu.env"
fi
# 默认复用已经验证分配的 GPU 的个人入口；其他机器用命令级环境变量覆盖。
GPU_PYTHON="${OPLAB_GPU_PYTHON:-/mnt/ai4s/zhouhaojie/hanlingkang/environment/bin/python-gpu}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
export TORCH_EXTENSIONS_DIR="$COURSE_ROOT/temp/torch_extensions"
export MAX_JOBS="${MAX_JOBS:-2}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export PYTHONPATH="$COURSE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$GPU_PYTHON" "$@"
