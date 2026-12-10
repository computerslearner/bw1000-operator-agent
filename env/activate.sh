# Source this file; changes apply only to this shell and children.
HLK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export HLK_ROOT
export TMPDIR="$HLK_ROOT/temp/install"
export XDG_CACHE_HOME="$HLK_ROOT/.cache/xdg"
export PIP_CACHE_DIR="$HLK_ROOT/.cache/pip"
export TORCH_EXTENSIONS_DIR="$HLK_ROOT/.cache/torch_extensions"
export TILELANG_CACHE_DIR="$HLK_ROOT/.cache/tilelang"
export TILELANG_TMP_DIR="$HLK_ROOT/temp/install/tilelang"
export PYTHONNOUSERSITE=1
export CMAKE_BUILD_PARALLEL_LEVEL=16
export MAX_JOBS=16
source /opt/dtk/env.sh
source "$HLK_ROOT/.venv/bin/activate"

# Selected physical card 05 / PCI 0000:b8:00.0 maps to HIP index 5.
export HIP_VISIBLE_DEVICES=5

# Project-local extracted development headers and libraries; no system installation.
export CPLUS_INCLUDE_PATH="$HLK_ROOT/runtime/sysroot/usr/include:${CPLUS_INCLUDE_PATH:-}"
export LIBRARY_PATH="$HLK_ROOT/runtime/sysroot/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$HLK_ROOT/runtime/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

export TVM_FFI_CACHE_DIR="$HLK_ROOT/.cache/tvm-ffi"
