"""加载 Softmax、RMSNorm、MatMul 的独立 CUDA 扩展。"""
import hashlib
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_advanced_cuda(target="exercises"):
    if target not in ("exercises", "solutions"):
        raise ValueError("target 只能是 exercises 或 solutions")
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("复杂算子需要 NVIDIA CUDA PyTorch")
    from torch.utils.cpp_extension import load
    source = ROOT / target / "advanced_cuda.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    local_headers = ROOT / "temp/python-dev/usr/include"
    includes = [str(local_headers / "python3.10"), str(local_headers)] if local_headers.exists() else []
    return load(name="oplab_advanced_" + digest, sources=[str(source)],
                extra_include_paths=includes, extra_cuda_cflags=["-O2", "-lineinfo"],
                verbose=False)
