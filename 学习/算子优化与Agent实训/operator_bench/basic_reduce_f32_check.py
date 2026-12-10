"""weekly-v2.0 OP02 ReduceSum correctness checks."""

import torch

from .cuda import load_cuda, ROOT


SHAPES = ((4, 64), (3, 33), (2, 1003), (128, 1024),
          (1, 4097), (128, 4097), (4, 16384), (256, 256))
ATOL = 1e-3
RTOL = 1e-5


def _inputs(shape, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.rand(shape, generator=generator, dtype=torch.float32) * 2.0 - 1.0
    return x.to(device)


def _special_inputs(device):
    rows, cols = 128, 4097
    tail = torch.zeros((rows, cols), device=device)
    tail[:, -1] = 1.0
    cancellation = torch.tensor([10000.0, 1.0, -10000.0, 1.0], device=device)
    cancellation = cancellation.repeat((1003 + 3) // 4)[:1003].repeat(2, 1)
    ones = torch.ones((4, 64), device=device)
    return [(tail,), (cancellation,), (ones,)]


def check_reduce_sum_f32(target="exercises", device="cuda", block=256):
    if device != "cuda":
        raise ValueError("OP02 CUDA 候选检查需要 device=cuda")
    module = load_cuda(target)
    checked = 0
    for shape in SHAPES:
        for seed in (2026, 2027):
            (x,) = (_inputs(shape, seed, device),)
            before = x.clone()
            expected = torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)
            result = module.reduce_sum(x, block)
            torch.cuda.synchronize()
            assert result.shape == (shape[0], 1)
            assert result.dtype == torch.float32 and result.device == x.device
            assert result.is_contiguous()
            torch.testing.assert_close(result, expected, atol=ATOL, rtol=RTOL)
            assert torch.equal(x, before), "reduce_sum 修改了输入"
            first = result.clone()
            x2 = x.clone()
            x2.flatten()[0] += 0.125
            second = module.reduce_sum(x2, block)
            torch.cuda.synchronize()
            torch.testing.assert_close(second, torch.sum(x2, dim=-1, keepdim=True), atol=ATOL, rtol=RTOL)
            torch.testing.assert_close(first, result, atol=0, rtol=0)
            checked += 1
    for (x,) in _special_inputs(device):
        result = module.reduce_sum(x, block)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, torch.sum(x, dim=-1, keepdim=True), atol=ATOL, rtol=RTOL)
        checked += 1
    return {"status": "ok", "target": target, "device": device, "task": "reduce_sum",
            "numeric_profile": "F32-v1", "block": block, "cases": checked,
            "source": str(ROOT / target / "cuda_ops.cu")}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--block", type=int, default=256)
    args = parser.parse_args()
    print(check_reduce_sum_f32(**vars(args)))


if __name__ == "__main__":
    main()
