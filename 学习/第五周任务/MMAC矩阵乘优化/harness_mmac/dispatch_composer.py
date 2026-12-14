"""Per-shape best MMAC dispatch auto-composer.

Generates clean, non-hardcoded TileLang-Hygon source combining the best
measured mid-range config and large-range config via generic CU block-count
dispatch, preserving K%tile_k!=0 tail guards and _GFX936_FP16_MMAC macro.
"""
from __future__ import annotations

from typing import Any, Mapping

from resource_estimator import estimate_mmac_resources


def _validate_cfg(cfg: Mapping[str, Any], label: str) -> dict[str, Any]:
    required = ("tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle")
    for key in required:
        if key not in cfg:
            raise ValueError(f"{label} missing key {key!r}")
    norm = {
        "tile_m": int(cfg["tile_m"]),
        "tile_n": int(cfg["tile_n"]),
        "tile_k": int(cfg["tile_k"]),
        "threads": int(cfg["threads"]),
        "num_stages": int(cfg["num_stages"]),
        "swizzle": bool(cfg["swizzle"]),
    }
    est = estimate_mmac_resources(
        m=2048, k=2048, n=2048,
        tile_m=norm["tile_m"], tile_n=norm["tile_n"], tile_k=norm["tile_k"],
        threads=norm["threads"], num_stages=norm["num_stages"],
    )
    if not est["feasible"]:
        raise ValueError(f"{label} config infeasible on BW1000: {est['warnings']}")
    return norm


def compose_mmac_source(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    cu_threshold_blocks_128: int = 80,
) -> str:
    """Compose a single build(m, k, n) module dispatching between mid_cfg and large_cfg."""
    mid = _validate_cfg(mid_cfg, "mid_cfg")
    large = _validate_cfg(large_cfg, "large_cfg")
    if not isinstance(cu_threshold_blocks_128, int) or cu_threshold_blocks_128 <= 0:
        raise ValueError("cu_threshold_blocks_128 must be a positive integer")

    return f'''"""Auto-composed BW1000 FP16->FP32->FP16 MMAC kernel (per-shape best dispatch).

Mid-range (blocks_128 < {cu_threshold_blocks_128}): {mid["tile_m"]}x{mid["tile_n"]}x{mid["tile_k"]}, threads={mid["threads"]}, stages={mid["num_stages"]}, swizzle={mid["swizzle"]}
Large-range (blocks_128 >= {cu_threshold_blocks_128}): {large["tile_m"]}x{large["tile_n"]}x{large["tile_k"]}, threads={large["threads"]}, stages={large["num_stages"]}, swizzle={large["swizzle"]}
"""
import torch
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    if blocks_128 >= {cu_threshold_blocks_128}:
        tile_m, tile_n, tile_k, threads, num_stages, swizzle = (
            {large["tile_m"]}, {large["tile_n"]}, {large["tile_k"]}, {large["threads"]}, {large["num_stages"]}, {large["swizzle"]}
        )
    else:
        tile_m, tile_n, tile_k, threads, num_stages, swizzle = (
            {mid["tile_m"]}, {mid["tile_n"]}, {mid["tile_k"]}, {mid["threads"]}, {mid["num_stages"]}, {mid["swizzle"]}
        )

    all_div = (m % tile_m == 0) and (n % tile_n == 0) and (k % tile_k == 0)

    if all_div and num_stages >= 2:
        if swizzle:
            @T.prim_func
            def gemm_pipe_sw(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
                with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                    T.import_source(_GFX936_FP16_MMAC)
                    left = T.alloc_shared((tile_m, tile_k), "float16")
                    right = T.alloc_shared((tile_k, tile_n), "float16")
                    acc = T.alloc_fragment((tile_m, tile_n), "float32")
                    T.annotate_layout({{
                        left: tilelang.layout.make_swizzled_layout(left),
                        right: tilelang.layout.make_swizzled_layout(right),
                    }})
                    T.clear(acc)
                    for bk in T.Pipelined(k // tile_k, num_stages=num_stages):
                        T.copy(A[bm * tile_m, bk * tile_k], left)
                        T.copy(B[bk * tile_k, bn * tile_n], right)
                        T.gemm(left, right, acc)
                    for i, j in T.Parallel(tile_m, tile_n):
                        C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

            return tilelang.compile(gemm_pipe_sw, target={{"kind": "hcu", "mcpu": arch}})

        @T.prim_func
        def gemm_pipe(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.clear(acc)
                for bk in T.Pipelined(k // tile_k, num_stages=num_stages):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm_pipe, target={{"kind": "hcu", "mcpu": arch}})

    if all_div:
        if swizzle:
            @T.prim_func
            def gemm_serial_sw(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
                with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                    T.import_source(_GFX936_FP16_MMAC)
                    left = T.alloc_shared((tile_m, tile_k), "float16")
                    right = T.alloc_shared((tile_k, tile_n), "float16")
                    acc = T.alloc_fragment((tile_m, tile_n), "float32")
                    T.annotate_layout({{
                        left: tilelang.layout.make_swizzled_layout(left),
                        right: tilelang.layout.make_swizzled_layout(right),
                    }})
                    T.clear(acc)
                    for bk in T.serial(k // tile_k):
                        T.copy(A[bm * tile_m, bk * tile_k], left)
                        T.copy(B[bk * tile_k, bn * tile_n], right)
                        T.gemm(left, right, acc)
                    for i, j in T.Parallel(tile_m, tile_n):
                        C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

            return tilelang.compile(gemm_serial_sw, target={{"kind": "hcu", "mcpu": arch}})

        @T.prim_func
        def gemm_serial(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm_serial, target={{"kind": "hcu", "mcpu": arch}})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, tile_n), T.ceildiv(m, tile_m), threads=threads) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            acc = T.alloc_fragment((tile_m, tile_n), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, tile_k)):
                for i, kk in T.Parallel(tile_m, tile_k):
                    gm = bm * tile_m + i
                    gk = bk * tile_k + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(tile_k, tile_n):
                    gk = bk * tile_k + kk
                    gn = bn * tile_n + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(tile_m, tile_n):
                gm = bm * tile_m + i
                gn = bn * tile_n + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={{"kind": "hcu", "mcpu": arch}})
'''
