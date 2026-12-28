"""Roofline and 80-CU wave-quantisation helpers for HIP-Forge v9."""
from __future__ import annotations

import math
from typing import Any, Sequence

BW1000_CU_COUNT = 80
BW1000_MEASURED_HBM_PEAK_GBPS = 1226.0
BW1000_REF_MMAC_F16_TFLOPS = 158.0
BW1000_REF_MMAC_F32_TFLOPS = 47.0


def _prod(values: Sequence[int]) -> int:
    return math.prod(int(v) for v in values)


def logical_io_bytes(task_key: str, dims: Sequence[int]) -> int:
    """Return minimum input-plus-output bytes for the v2 task contract."""
    if task_key == "add_relu_fp16_v1":
        n = int(dims[0]); return 6 * n
    if task_key == "silu_fp16_dev_v1":
        n = int(dims[0]); return 4 * n
    if task_key == "swiglu_fp16_v1":
        t, i = map(int, dims[:2]); return 6 * t * i
    if task_key == "reduce_sum_v1":
        m, n = map(int, dims[:2]); return 2 * m * n + 4 * m
    if task_key == "softmax_v1":
        m, n = map(int, dims[:2]); return 4 * m * n
    if task_key == "rmsnorm_v1":
        m, n = map(int, dims[:2]); return 4 * m * n + 2 * n
    if task_key == "layernorm_compat_v1":
        m, n = map(int, dims[:2]); return 4 * m * n + 4 * n
    if task_key == "residual_rmsnorm_v1":
        m, n = map(int, dims[:2]); return 6 * m * n + 2 * n
    if task_key == "matmul_v1":
        m, n, k = map(int, dims[:3]); return 2 * (m * k + k * n + m * n)
    if task_key == "matmul_bias_silu_v1":
        m, n, k = map(int, dims[:3]); return 2 * (m * k + k * n + m * n + n)
    return 4 * _prod(dims)


def logical_flops(task_key: str, dims: Sequence[int]) -> int:
    """Return a conservative lower bound on arithmetic work."""
    if task_key in ("matmul_v1", "matmul_bias_silu_v1"):
        m, n, k = map(int, dims[:3]); base = 2 * m * n * k
        return base + (5 * m * n if task_key.endswith("bias_silu_v1") else 0)
    if task_key in ("add_relu_fp16_v1",):
        return int(dims[0])
    if task_key in ("silu_fp16_dev_v1",):
        return 5 * int(dims[0])
    if task_key in ("swiglu_fp16_v1",):
        return 10 * _prod(dims[:2])
    if task_key in ("reduce_sum_v1",):
        m, n = map(int, dims[:2]); return 2 * m * n
    if task_key in ("softmax_v1", "rmsnorm_v1", "layernorm_compat_v1", "residual_rmsnorm_v1"):
        m, n = map(int, dims[:2]); return 8 * m * n
    return _prod(dims)


def compute_wave_efficiency(grid_blocks: int | None, cu_count: int = BW1000_CU_COUNT) -> dict[str, Any]:
    if grid_blocks is None:
        return {"grid_blocks": None, "waves": None, "tail_util": None, "wave_eff": None}
    g = max(0, int(grid_blocks)); cu = max(1, int(cu_count))
    waves = g / cu
    tail = (g % cu or cu) / cu
    wave_eff = g / (math.ceil(g / cu) * cu) if g else 0.0
    return {"grid_blocks": g, "waves": round(waves, 2), "tail_util": round(tail, 3), "wave_eff": round(wave_eff, 3)}


def compute_shape_roofline(
    task_key: str,
    dims: Sequence[int],
    median_us: float | None,
    *,
    grid_blocks: int | None = None,
    precision: str = "",
) -> dict[str, Any]:
    wave = compute_wave_efficiency(grid_blocks)
    if median_us is None or float(median_us) <= 0:
        return {"bottleneck": None, "achieved_gbps": None, "achieved_tflops": None,
                "roof_util": None, "headroom_pct": None, "wave_eff": wave["wave_eff"], "wave": wave}
    us = float(median_us)
    gbps = logical_io_bytes(task_key, dims) / (us * 1_000.0)
    tflops = logical_flops(task_key, dims) / (us * 1_000_000.0)
    ref_tflops = BW1000_REF_MMAC_F16_TFLOPS if precision.startswith("f16") else BW1000_REF_MMAC_F32_TFLOPS
    mem_util = gbps / BW1000_MEASURED_HBM_PEAK_GBPS
    compute_util = tflops / ref_tflops if task_key.startswith("matmul") else 0.0
    util = max(mem_util, compute_util)
    bottleneck = "compute" if compute_util > mem_util else "memory"
    return {"bottleneck": bottleneck, "achieved_gbps": round(gbps, 3), "achieved_tflops": round(tflops, 6),
            "roof_util": round(util, 6), "headroom_pct": round(max(0.0, 1.0 - util) * 100.0, 1),
            "wave_eff": wave["wave_eff"], "wave": wave}
