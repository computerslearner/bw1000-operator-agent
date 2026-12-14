"""Deterministic ReduceSum template generator & per-regime auto-dispatcher.

Generates clean, non-hardcoded TileLang-Hygon FP32 ReduceSum source combining
the best measured low-row config (m < cu_threshold_rows, e.g. R05/R07) and
high-row config (m >= cu_threshold_rows, e.g. R06), preserving exact module
contract `def build(m, n, *, block=256, threads=128)`, tail column guards,
and single-AllReduce discipline.
"""
from __future__ import annotations

from typing import Any, Mapping

from reduce_resource_estimator import estimate_reduce_resources


def _norm_cfg(cfg: Mapping[str, Any], label: str) -> dict[str, Any]:
    for key in ("strategy", "threads", "unroll"):
        if key not in cfg:
            raise ValueError(f"{label} missing required key {key!r}")
    norm = {
        "strategy": str(cfg["strategy"]),
        "threads": int(cfg["threads"]),
        "unroll": int(cfg["unroll"]),
        "split_k": int(cfg.get("split_k", 1)),
    }
    est = estimate_reduce_resources(
        m=4, n=16384,
        strategy=norm["strategy"],
        threads=norm["threads"],
        unroll=norm["unroll"],
        split_k=norm["split_k"],
    )
    if not est["feasible"]:
        raise ValueError(f"{label} config infeasible on BW1000: {est['warnings']}")
    return norm


def _emit_kernel_builder(fn_name: str, cfg: dict[str, Any]) -> str:
    strat = cfg["strategy"]
    th = cfg["threads"]
    unr = cfg["unroll"]
    sk = cfg["split_k"]

    if strat == "reg_unroll":
        # Per-thread unrolled register accumulation across aligned chunks + explicit scalar tail guard,
        # merged into ONE 1D partial[lane] before a single T.reduce_sum(partial, total, dim=0).
        acc_inits = "\n".join(f"            acc{i} = T.alloc_fragment(({th},), \"float32\")" for i in range(unr))
        acc_clears = "\n".join(f"                acc{i}[lane] = T.Cast(\"float32\", 0.0)" for i in range(unr))
        acc_loads = "\n".join(
            f"                    acc{i}[lane] = acc{i}[lane] + X[row, base + {i * th} + lane]"
            for i in range(unr)
        )
        acc_merge = " + ".join(f"acc{i}[lane]" for i in range(unr))
        stride = th * unr
        return f'''def {fn_name}(m, n, arch):
    full_chunks = n // {stride}
    tail_start = full_chunks * {stride}
    tail_iters = (n - tail_start + {th} - 1) // {th}

    @T.prim_func
    def reduce_reg_unroll(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads={th}) as row:
{acc_inits}
            partial = T.alloc_fragment(({th},), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel({th}):
{acc_clears}
                for c in T.serial(full_chunks):
                    base = c * {stride}
{acc_loads}
                val = {acc_merge}
                for t in T.serial(tail_iters):
                    col = tail_start + t * {th} + lane
                    if col < n:
                        val = val + X[row, col]
                partial[lane] = val
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(reduce_reg_unroll, target={{"kind": "hcu", "mcpu": arch}})
'''

    if strat == "shared_vec":
        # Shared-memory staged vectorized T.copy over aligned chunks + scalar tail guard + single reduce.
        tile = th * unr
        acc_sum = " + ".join(f"buf[0, lane * {unr} + {i}]" for i in range(unr))
        return f'''def {fn_name}(m, n, arch):
    full_chunks = n // {tile}
    tail_start = full_chunks * {tile}
    tail_iters = (n - tail_start + {th} - 1) // {th}

    @T.prim_func
    def reduce_shared_vec(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads={th}) as row:
            buf = T.alloc_shared((1, {tile}), "float32")
            partial = T.alloc_fragment(({th},), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel({th}):
                partial[lane] = T.Cast("float32", 0.0)
            for c in T.serial(full_chunks):
                T.copy(X[row, c * {tile}], buf)
                for lane in T.Parallel({th}):
                    partial[lane] = partial[lane] + ({acc_sum})
            for lane in T.Parallel({th}):
                for t in T.serial(tail_iters):
                    col = tail_start + t * {th} + lane
                    if col < n:
                        partial[lane] = partial[lane] + X[row, col]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(reduce_shared_vec, target={{"kind": "hcu", "mcpu": arch}})
'''

    # two_stage_split: stage 1 splits each row across `sk` blocks, stage 2 merges `sk` partials.
    return f'''def {fn_name}(m, n, arch):
    splits = {sk}
    chunk_len = (n + splits - 1) // splits
    step_iters = (chunk_len + {th} - 1) // {th}

    @T.prim_func
    def reduce_part(X: T.Tensor((m, n), "float32"), P: T.Tensor((m, splits), "float32")):
        with T.Kernel(splits, m, threads={th}) as (sp, row):
            partial = T.alloc_fragment(({th},), "float32")
            total = T.alloc_fragment((1,), "float32")
            seg_start = sp * chunk_len
            seg_end = T.min(seg_start + chunk_len, n)
            for lane in T.Parallel({th}):
                acc = T.Cast("float32", 0.0)
                for step in T.serial(step_iters):
                    col = seg_start + step * {th} + lane
                    if col < seg_end:
                        acc = acc + X[row, col]
                partial[lane] = acc
            T.reduce_sum(partial, total, dim=0)
            P[row, sp] = total[0]

    @T.prim_func
    def reduce_merge(P: T.Tensor((m, splits), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=64) as row:
            partial = T.alloc_fragment((64,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(64):
                if lane < splits:
                    partial[lane] = P[row, lane]
                else:
                    partial[lane] = T.Cast("float32", 0.0)
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    fn_part = tilelang.compile(reduce_part, target={{"kind": "hcu", "mcpu": arch}})
    fn_merge = tilelang.compile(reduce_merge, target={{"kind": "hcu", "mcpu": arch}})

    def run_split(X, Y):
        part_buf = torch.empty((m, splits), device=X.device, dtype=torch.float32)
        fn_part(X, part_buf)
        fn_merge(part_buf, Y)

    run_split.get_kernel_source = lambda: fn_part.get_kernel_source() + "\\n// --- MERGE ---\\n" + fn_merge.get_kernel_source()
    return run_split
'''


def compose_reduce_source(
    *,
    low_m_cfg: Mapping[str, Any],
    high_m_cfg: Mapping[str, Any],
    cu_threshold_rows: int = 80,
) -> str:
    """Compose a unified build(m, n, *, block=256, threads=128) module."""
    low = _norm_cfg(low_m_cfg, "low_m_cfg")
    high = _norm_cfg(high_m_cfg, "high_m_cfg")
    if not isinstance(cu_threshold_rows, int) or cu_threshold_rows <= 0:
        raise ValueError("cu_threshold_rows must be a positive integer")

    low_builder = _emit_kernel_builder("_build_low_m", low)
    high_builder = _emit_kernel_builder("_build_high_m", high)

    return f'''"""Auto-composed BW1000 FP32 ReduceSum kernel (per-regime structural dispatch).

Low-row regime (m < {cu_threshold_rows}): strategy={low["strategy"]}, threads={low["threads"]}, unroll={low["unroll"]}, split_k={low["split_k"]}
High-row regime (m >= {cu_threshold_rows}): strategy={high["strategy"]}, threads={high["threads"]}, unroll={high["unroll"]}, split_k={high["split_k"]}
"""
import torch
import tilelang
import tilelang.language as T


{low_builder}

{high_builder}

def build(m, n, *, block=256, threads=128):
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if m < {cu_threshold_rows}:
        return _build_low_m(m, n, arch)
    return _build_high_m(m, n, arch)
'''
