"""FP32 Add+ReLU contract. Validation is outside the timed reference."""
import torch


def validate_inputs(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise ValueError("inputs must be torch tensors")
    if a.ndim != 1 or a.numel() == 0 or a.shape != b.shape:
        raise ValueError("inputs must have the same positive one-dimensional shape")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("this task requires float32 inputs")
    if a.device != b.device or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("inputs must be contiguous and on the same device")
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError("inputs must be finite")


def reference(a, b):
    return torch.relu(a + b)


def make_inputs(n, seed, *, device, pattern="random"):
    if type(n) is not int or n <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("n must be positive and seed must be nonnegative integers")
    generator = torch.Generator(device=device).manual_seed(seed)
    if pattern == "random":
        a = torch.randn(n, dtype=torch.float32, device=device, generator=generator)
        b = torch.randn(n, dtype=torch.float32, device=device, generator=generator)
    elif pattern == "zeros":
        a = torch.zeros(n, dtype=torch.float32, device=device)
        b = torch.zeros_like(a)
    elif pattern == "alternating":
        a = torch.arange(n, device=device).remainder(2).float().mul_(2).sub_(1)
        b = torch.full_like(a, 0.25)
    elif pattern == "tail_probe":
        a = torch.ones(n, dtype=torch.float32, device=device)
        b = torch.full_like(a, 2.0)
    else:
        raise ValueError(f"unknown input pattern: {pattern}")
    return a, b
