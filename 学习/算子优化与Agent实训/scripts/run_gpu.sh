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
# Conda base 的 CC/CXX 可能生成系统 libstdc++ 无法加载的扩展。
# 本课程默认使用系统工具链；显式替换时成对设置 OPLAB_CC/OPLAB_CXX。
export CC="${OPLAB_CC:-/usr/bin/gcc}"
export CXX="${OPLAB_CXX:-/usr/bin/g++}"
export PYTHONPATH="$COURSE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$GPU_PYTHON" "$@"
