"""weekly-v2.0 OP01 Add+ReLU correctness checks."""

import torch

from .advanced_f32_reference import configure_cuda_precision
from .cuda import load_cuda, ROOT


SHAPES = (128, 31, 33, 1003, 1024, 4097, 65536, 1048576)


def _inputs(n, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = (torch.rand((n,), generator=generator) * 2.0 - 1.0).float()
    b = (torch.rand((n,), generator=generator) * 2.0 - 1.0).float()
    return a.to(device), b.to(device)


def _special_inputs(device):
    n = 1003
    a = torch.tensor(([1.0, -1.0, 2.0, -2.0] * ((n + 3) // 4))[:n], device=device)
    b = torch.tensor(([-2.0, 2.0, -1.0, 1.0] * ((n + 3) // 4))[:n], device=device)
    zeros = torch.zeros(31, device=device)
    return [(a, b), (zeros, zeros.clone())]


def check_add_relu_f32(target="exercises", device="cuda", block=256):
    if device != "cuda":
        raise ValueError("OP01 CUDA 候选检查需要 device=cuda")
    configure_cuda_precision()
    module = load_cuda(target)
    checked = 0
    for n in SHAPES:
        for seed in (2026, 2027):
            a, b = _inputs(n, seed, device)
            before_a, before_b = a.clone(), b.clone()
            expected = torch.relu(a + b)
            result = module.add_relu(a, b, block)
            torch.cuda.synchronize()
            assert result.shape == (n,) and result.dtype == torch.float32
            assert result.device == a.device and result.is_contiguous()
            torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)
            assert torch.equal(a, before_a) and torch.equal(b, before_b)
            first = result.clone()
            a2, b2 = a.clone(), b.clone()
            a2[0] += 0.125
            second = module.add_relu(a2, b2, block)
            torch.cuda.synchronize()
            torch.testing.assert_close(second, torch.relu(a2 + b2), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(first, result, atol=0, rtol=0)
            checked += 1
    for a, b in _special_inputs(device):
        result = module.add_relu(a, b, block)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, torch.relu(a + b), atol=1e-6, rtol=1e-6)
        checked += 1
    return {"status": "ok", "target": target, "device": device, "task": "add_relu",
            "numeric_profile": "F32-v1", "block": block, "cases": checked,
            "source": str(ROOT / target / "cuda_ops.cu")}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--block", type=int, default=256)
    args = parser.parse_args()
    print(check_add_relu_f32(**vars(args)))


if __name__ == "__main__":
    main()
