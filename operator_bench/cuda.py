"""按源码内容区分编译缓存；具体接口参见 docs/sources.md 的 PyTorch 2.5 文档。"""
import hashlib
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_cuda(target='exercises'):
    if target not in ('exercises', 'solutions'):
        raise ValueError('target 只能是 exercises 或 solutions')
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError('本章需要 NVIDIA CUDA PyTorch；WSL 核显和 DCU 使用其他章节')
    from torch.utils.cpp_extension import load
    source = ROOT / target / 'cuda_ops.cu'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    # 共用环境缺少 Python.h 时使用项目内解包的官方开发头文件，不改系统。
    local_headers = ROOT / 'temp/python-dev/usr/include'
    includes = [str(local_headers / 'python3.10'), str(local_headers)] if local_headers.exists() else []
    return load(name='oplab_' + digest, sources=[str(source)], extra_include_paths=includes,
                extra_cuda_cflags=['-O2', '-lineinfo'], verbose=False)
