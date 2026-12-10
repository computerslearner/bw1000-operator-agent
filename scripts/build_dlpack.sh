#!/usr/bin/env bash
# Rebuild the recorded, HIP-compatible local DLPack source.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source env/activate.sh
python -m pip --isolated wheel --no-cache-dir --no-deps --no-build-isolation third_party/torch-c-dlpack-ext --wheel-dir packages
python -m pip --isolated install --no-deps --force-reinstall packages/torch_c_dlpack_ext-0.1.5+hlk.hip1-*.whl
python -c 'import torch; import torch_c_dlpack_ext; print("DLPACK_HIP_IMPORT_PASSED")'
