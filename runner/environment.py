"""Minimal worker environment and read-only device monitoring."""
import json
import os
import subprocess
from runner.contract import ROOT


def child_environment():
    names = ("PATH HOME LANG LC_ALL TZ LD_LIBRARY_PATH LIBRARY_PATH C_INCLUDE_PATH "
             "CPLUS_INCLUDE_PATH ROCM_PATH HIP_PATH DTKROOT HYHAL_PATH AMDGPU_TARGETS "
             "MIOPEN_FIND_MODE VIRTUAL_ENV HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES "
             "CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL TMPDIR XDG_CACHE_HOME "
             "TORCH_EXTENSIONS_DIR TILELANG_CACHE_DIR TILELANG_TMP_DIR TVM_FFI_CACHE_DIR").split()
    env = {name: os.environ[name] for name in names if name in os.environ}
    env.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1", TILELANG_DISABLE_CACHE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def device_snapshot():
    try:
        result = subprocess.run(
            ["/opt/hyhal/bin/hy-smi", "-d", "1", "--showuse", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5, check=True)
        return {"status": "recorded", "data": json.loads(result.stdout),
                "meaning": "instantaneous sample; not proof of exclusive access"}
    except Exception as exc:
        return {"status": "not_available", "reason": repr(exc)}
