"""weekly-v2.0 OP01/F32-v1: CPU input generation and independent reference."""
import torch


def validate_inputs(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise ValueError("inputs must be tensors")
    if a.ndim != 1 or not a.numel() or a.shape != b.shape:
        raise ValueError("inputs must have the same positive one-dimensional shape")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("OP01/F32-v1 requires float32")
    if a.device != b.device or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("inputs must be contiguous and on the same device")
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError("inputs must be finite")


def reference(a, b):
    return torch.relu(a + b)


def make_inputs(case):
    n, pattern = case["N"], case["pattern"]
    if pattern == "uniform":
        generator = torch.Generator(device="cpu").manual_seed(case["seed"])
        a = torch.rand(n, generator=generator, dtype=torch.float32) * 2 - 1
        b = torch.rand(n, generator=generator, dtype=torch.float32) * 2 - 1
    elif pattern == "sign_combo":
        a = torch.tensor([1., -1., 2., -2.]).repeat((n + 3) // 4)[:n].contiguous()
        b = torch.tensor([-2., 2., -1., 1.]).repeat((n + 3) // 4)[:n].contiguous()
    elif pattern == "zeros":
        a, b = torch.zeros(n), torch.zeros(n)
    else:
        raise ValueError("unknown OP01 input pattern")
    validate_inputs(a, b)
    return a, b
