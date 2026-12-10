"""复杂算子的独立正确性检查，使用正式任务的 FP16 输入和输出约定。"""
import torch
from .advanced_cuda import load_advanced_cuda

SHAPES = ((1, 128), (16, 256), (7, 1003), (32, 8192))
MATMUL_TASKS = ("matmul", "matmul_tiled")
SOFTMAX_TASKS = ("softmax", "softmax_warp")
RMSNORM_TASKS = ("rmsnorm", "rmsnorm_warp")


def check_advanced(target="exercises", device="cuda", task="softmax", block=256, tile=0):
    if device != "cuda":
        raise ValueError("复杂 CUDA 算子检查需要 device=cuda")
    module = load_advanced_cuda(target)
    checked = 0
    torch.manual_seed(23)
    for rows, cols in SHAPES:
        if task in MATMUL_TASKS:
            a = torch.randn((rows, cols), device=device, dtype=torch.float16)
            b = torch.randn((cols, 17), device=device, dtype=torch.float16)
            before_a, before_b = a.clone(), b.clone()
            args = (a, b, block, tile) if task == 'matmul_tiled' else (a, b, block)
            y = getattr(module, task)(*args)
            expected = torch.matmul(a, b)
        else:
            x = torch.randn((rows, cols), device=device, dtype=torch.float16)
            if task in SOFTMAX_TASKS:
                x[0, 0] = 10000
                x[0, 1] = 9999
                before = x.clone()
                y = getattr(module, task)(x, block)
                expected = torch.softmax(x, dim=-1)
            elif task in RMSNORM_TASKS:
                gamma = torch.randn(cols, device=device, dtype=torch.float16)
                before, before_gamma = x.clone(), gamma.clone()
                y = getattr(module, task)(x, gamma, block)
                expected = torch.nn.functional.rms_norm(x, (cols,), gamma, eps=1e-5)
            else:
                raise ValueError("未知复杂算子")
        assert y.shape == expected.shape and y.dtype == expected.dtype and y.device == expected.device
        tolerance = 2e-2 if task in MATMUL_TASKS else 5e-3
        torch.testing.assert_close(y, expected, rtol=tolerance, atol=tolerance)
        if task in MATMUL_TASKS:
            assert torch.equal(a, before_a) and torch.equal(b, before_b)
            torch.testing.assert_close(getattr(module, task)(*args), y, rtol=0, atol=0)
        elif task in RMSNORM_TASKS:
            assert torch.equal(x, before) and torch.equal(gamma, before_gamma)
        else:
            assert torch.equal(x, before)
        checked += 1
    return {"status": "ok", "target": target, "device": device, "task": task,
            "block": block, "tile": tile, "cases": checked}
