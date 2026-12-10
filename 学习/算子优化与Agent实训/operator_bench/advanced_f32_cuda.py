"""Load the weekly-v2.0 CUDA implementation for the three new tasks."""

import hashlib
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
F32_TASKS = ("matmul_f32", "matmul_f32_tiled", "matmul_f32_bk16", "matmul_f32_bk32", "matmul_f32_row_bk16", "matmul_f32_row_bk32", "softmax_f32", "rmsnorm_f32", "layer_norm", "matmul_bias_silu", "residual_rms_norm")


def load_advanced_f32_cuda(target="exercises"):
    if target not in ("exercises", "solutions"):
        raise ValueError("target 只能是 exercises 或 solutions")
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("F32 复杂算子需要 NVIDIA CUDA PyTorch")
    from torch.utils.cpp_extension import load

    source = ROOT / target / "advanced_f32_cuda.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    local_headers = ROOT / "temp/python-dev/usr/include"
    includes = [str(local_headers / "python3.10"), str(local_headers)] if local_headers.exists() else []
    return load(
        name="oplab_advanced_f32_" + digest,
        sources=[str(source)],
        extra_include_paths=includes,
        extra_cuda_cflags=["-O2", "-lineinfo"],
        verbose=False,
    )
