"""第 5 周补充：Softmax/RMSNorm/ReduceSum 的阶段代理与优化候选对照。

完整 CUDA kernel 是一个整体，不能仅靠 Python 时间戳声称看到了 kernel 内部阶段。
本脚本因此保存两类证据：
1. `operator_bench.benchmark` 对 baseline/warp 候选的完整 Event、wall；
2. 将 PyTorch 参考拆成统计、归约和写回的阶段代理，帮助提出优化假设。

运行：
    bash scripts/run_gpu.sh -m exercises.reduction_profile \
        --output-dir results/learning/09_reduction_profile/run1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "softmax": ((128, 1024), (256, 4096), (7, 1003)),
    "rmsnorm": ((128, 1024), (256, 4096), (7, 1003)),
    "reduce_sum": ((128, 4097), (512, 1024), (7, 1003)),
}
VARIANTS = {
    "softmax": ("softmax", "softmax_warp"),
    "rmsnorm": ("rmsnorm", "rmsnorm_warp"),
    "reduce_sum": ("reduce_sum", "reduce_sum_warp"),
}


def measure(fn, warmup=10, repeats=50, groups=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    groups_ms = []
    for _ in range(groups):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        groups_ms.append(start.elapsed_time(end) / repeats)
    return {"groups_ms": groups_ms, "median_ms": statistics.median(groups_ms),
            "p90_ms": percentile(groups_ms, 0.90), "warmup": warmup,
            "repeats": repeats, "groups": groups}


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def reference_stages(kind, x, gamma=None):
    """阶段代理：只描述参考表达式的耗时，不冒充自定义 kernel 内部时间。"""
    if kind == "softmax":
        xf = x.float()
        stages = {
            "statistics_max": lambda: xf.amax(dim=-1, keepdim=True),
            "exp_transform": lambda: torch.exp(xf - xf.amax(dim=-1, keepdim=True)),
            "sum_reduction": lambda: torch.exp(xf - xf.amax(dim=-1, keepdim=True)).sum(dim=-1, keepdim=True),
            "normalize_writeback": lambda: torch.softmax(xf, dim=-1).to(torch.float16),
        }
    elif kind == "rmsnorm":
        xf, gf = x.float(), gamma.float()
        stages = {
            "square_and_mean": lambda: (xf * xf).mean(dim=-1, keepdim=True),
            "rsqrt_scale": lambda: torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5),
            "scale_and_writeback": lambda: (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5) * gf).half(),
        }
    else:
        stages = {
            "row_reduction": lambda: x.sum(dim=-1, keepdim=True),
            "writeback_shape": lambda: x.sum(dim=-1, keepdim=True).contiguous(),
        }
    return {name: measure(fn) for name, fn in stages.items()}


def run_benchmark(output_dir, task, variant, shape, block=256):
    rows, cols = shape
    report = output_dir / f"{variant}-r{rows}-c{cols}.json"
    command = [sys.executable, "-m", "operator_bench.benchmark", "--target", "exercises",
               "--task", variant, "--rows", str(rows), "--n", str(cols), "--block", str(block),
               "--timing-metric", "event", "--output", str(report)]
    if task == "reduce_sum":
        command += ["--rows", str(rows), "--n", str(cols)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
    (output_dir / f"{variant}-r{rows}-c{cols}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{variant} {shape} 失败")
    data = json.loads(report.read_text(encoding="utf-8"))
    if data.get("status") != "ok" or data.get("correct") is not True:
        raise RuntimeError(f"{variant} {shape} 未通过正确性")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block", type=int, default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 NVIDIA CUDA")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    summary, phases = [], []
    torch.manual_seed(17)
    for task, shapes in CASES.items():
        for rows, cols in shapes:
            x = torch.randn((rows, cols), device="cuda", dtype=torch.float16)
            gamma = torch.randn((cols,), device="cuda", dtype=torch.float16) if task == "rmsnorm" else None
            for phase, timing in reference_stages(task, x, gamma).items():
                phases.append({"task": task, "rows": rows, "cols": cols, "phase": phase,
                               "median_us": timing["median_ms"] * 1000,
                               "p90_us": timing["p90_ms"] * 1000})
            for variant in VARIANTS[task]:
                data = run_benchmark(output_dir, task, variant, (rows, cols), args.block)
                summary.append({"task": task, "variant": variant, "rows": rows, "cols": cols,
                                "candidate_event_us": data["candidate_timing"]["event_ms"] * 1000,
                                "candidate_event_p90_us": percentile(data["candidate_timing"]["event_groups_ms"], .90) * 1000,
                                "reference_event_us": data["reference_timing"]["event_ms"] * 1000,
                                "speedup_vs_reference": data["speedup"],
                                "source_sha256": data["source_sha256"]})
    for name, rows in (("summary.csv", summary), ("reference-phases.csv", phases)):
        with (output_dir / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / "run-info.json").write_text(json.dumps({"status": "ok", "seed": 17,
        "block": args.block, "cases": CASES,
        "note": "reference-phases 是阶段代理；candidate kernel 仍以完整 Event 为准"}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
