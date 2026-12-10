#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source env/activate.sh
python -c 'import torch; import torch_c_dlpack_ext; print("DLPack HIP ready")'
cd third_party/tilelang-hygon
test "$(git rev-parse HEAD)" = 28bb2c7e214323efdebefea7d4772970db48c6c0
git submodule status --recursive > "$HLK_ROOT/env/tilelang_submodules.txt"
if grep -E '^[+-U]' "$HLK_ROOT/env/tilelang_submodules.txt"; then exit 1; fi
export CMAKE_ARGS="-DUSE_CUDA=OFF -DUSE_ROCM=/opt/dtk -DUSE_HCU=ON"
python -m pip --isolated install -e . -v --no-deps --no-build-isolation --config-settings=cmake.build-type=Release
cd -- "$HLK_ROOT"
python -c 'import tilelang,torch; print("TileLang:",tilelang.__version__,tilelang.__file__); print("Torch:",torch.__version__)'
python -m pip check
python -m pip freeze > env/packages.txt
printf '\nTILELANG_BUILD_PASSED\n'
