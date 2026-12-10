"""一次只测一个参考阶段，配合第 5 周手动实践手册使用。

示例：
    bash scripts/run_gpu.sh -m exercises.phase_measure \
        --task softmax --rows 128 --cols 1024 --phase sum_reduction
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from .reduction_profile import percentile


PHASES = {
    "softmax": ("statistics_max", "exp_transform", "sum_reduction", "normalize_writeback"),
    "rmsnorm": ("square_and_mean", "rsqrt_scale", "scale_and_writeback"),
    "reduce_sum": ("row_reduction", "writeback_shape"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(PHASES))
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--groups", type=int, default=5)
    args = parser.parse_args()
    if args.phase not in PHASES[args.task]:
        parser.error(f"{args.task} 的 phase 必须是 {PHASES[args.task]}")
    if not torch.cuda.is_available():
        raise RuntimeError("需要 NVIDIA CUDA")
    torch.manual_seed(17)
    x = torch.randn((args.rows, args.cols), device="cuda", dtype=torch.float16)
    xf = x.float()
    gamma = torch.randn((args.cols,), device="cuda", dtype=torch.float16) if args.task == "rmsnorm" else None
    if args.task == "softmax":
        functions = {
            "statistics_max": lambda: xf.amax(dim=-1, keepdim=True),
            "exp_transform": lambda: torch.exp(xf - xf.amax(dim=-1, keepdim=True)),
            "sum_reduction": lambda: torch.exp(xf - xf.amax(dim=-1, keepdim=True)).sum(dim=-1, keepdim=True),
            "normalize_writeback": lambda: torch.softmax(xf, dim=-1).to(torch.float16),
        }
    elif args.task == "rmsnorm":
        gf = gamma.float()
        functions = {
            "square_and_mean": lambda: (xf * xf).mean(dim=-1, keepdim=True),
            "rsqrt_scale": lambda: torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5),
            "scale_and_writeback": lambda: (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5) * gf).half(),
        }
    else:
        functions = {
            "row_reduction": lambda: x.sum(dim=-1, keepdim=True),
            "writeback_shape": lambda: x.sum(dim=-1, keepdim=True).contiguous(),
        }
    fn = functions[args.phase]
    # 这里仅测选中的一个阶段，避免用户误以为其他阶段也被包含。
    samples = []
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    for _ in range(args.groups):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(args.repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.repeats)
    result = {
        "task": args.task,
        "phase": args.phase,
        "shape": [args.rows, args.cols],
        "seed": 17,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "groups": args.groups,
        "event_groups_ms": samples,
        "median_us": statistics.median(samples) * 1000,
        "p90_us": percentile(samples, 0.90) * 1000,
        "note": "参考表达式阶段代理，不是自定义 kernel 内部的逐阶段硬件计数",
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
