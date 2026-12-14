"""Pre-launch hardware resource estimator for BW1000 (gfx936) FP32 ReduceSum.

Computes grid blocks, wave count, CU fill ratio, LDS usage, cross-wave sync
requirement, and feasibility warnings BEFORE compiling or spending GPU budget.
"""
from __future__ import annotations

import math
from typing import Any

BW1000_CU_COUNT = 80
BW1000_WAVE_SIZE = 64
BW1000_MAX_THREADS_PER_BLOCK = 1024
BW1000_MAX_THREADS_PER_CU = 2560
BW1000_MAX_LDS_BYTES_PER_BLOCK = 65536
BW1000_MAX_LDS_BYTES_PER_CU = 65536

VALID_STRATEGIES = {"reg_unroll", "shared_vec", "two_stage_split", "hip_direct_vec4"}


def estimate_reduce_resources(
    *,
    m: int,
    n: int,
    strategy: str,
    threads: int,
    unroll: int = 2,
    split_k: int = 1,
) -> dict[str, Any]:
    """Estimate BW1000 hardware resources for a ReduceSum configuration."""
    warnings: list[str] = []
    feasible = True

    if strategy not in VALID_STRATEGIES:
        feasible = False
        warnings.append(f"Unknown strategy {strategy!r}; expected one of {sorted(VALID_STRATEGIES)}")
    if threads <= 0 or threads > BW1000_MAX_THREADS_PER_BLOCK:
        feasible = False
        warnings.append(f"threads={threads} outside (0, {BW1000_MAX_THREADS_PER_BLOCK}]")
    if threads % BW1000_WAVE_SIZE != 0:
        warnings.append(f"threads={threads} is not a multiple of wave64 ({BW1000_WAVE_SIZE})")
    if unroll not in (1, 2, 4, 8):
        feasible = False
        warnings.append(f"unroll={unroll} must be in (1, 2, 4, 8)")
    if split_k <= 0 or split_k > 64:
        feasible = False
        warnings.append(f"split_k={split_k} must be in [1, 64]")
    if strategy != "two_stage_split" and split_k != 1:
        warnings.append(f"split_k={split_k} ignored for single-kernel strategy={strategy!r}")
        split_k = 1

    eff_split = split_k if strategy == "two_stage_split" else 1
    tile_cols = max(1, threads * max(1, unroll))
    grid_blocks = int(m) * eff_split
    waves_per_block = max(1, math.ceil(max(1, threads) / BW1000_WAVE_SIZE))
    total_waves = grid_blocks * waves_per_block
    cu_fill_ratio = round(grid_blocks / BW1000_CU_COUNT, 3)

    # LDS estimate:
    # - hip_direct_vec4: 0 B for single wave64 (<=64 threads), else (threads/64)*4 B for cross-wave reduction
    # - reg_unroll / two_stage_split: TileLang AllReduce uses ~threads*4 bytes (or 0 if single wave64)
    # - shared_vec: stages tile_cols floats in LDS + reduction scratch
    if strategy == "hip_direct_vec4":
        reduce_lds = 0 if threads <= BW1000_WAVE_SIZE else (waves_per_block * 4)
        stage_lds = 0
    else:
        reduce_lds = 0 if threads <= BW1000_WAVE_SIZE else threads * 4
        stage_lds = tile_cols * 4 if strategy == "shared_vec" else 0
    lds_bytes = stage_lds + reduce_lds
    if lds_bytes > BW1000_MAX_LDS_BYTES_PER_BLOCK:
        feasible = False
        warnings.append(f"LDS {lds_bytes} B exceeds 64 KiB/block limit")

    max_blocks_by_threads = BW1000_MAX_THREADS_PER_CU // max(1, threads)
    max_blocks_by_lds = (BW1000_MAX_LDS_BYTES_PER_CU // lds_bytes) if lds_bytes > 0 else 32
    est_max_blocks_per_cu = min(32, max_blocks_by_threads, max_blocks_by_lds)

    cross_wave_sync = threads > BW1000_WAVE_SIZE
    launch_count = 2 if strategy == "two_stage_split" else 1
    k_iters_per_block = math.ceil(math.ceil(n / eff_split) / tile_cols)

    if grid_blocks < BW1000_CU_COUNT:
        warnings.append(
            f"CU underfill: grid_blocks={grid_blocks} < {BW1000_CU_COUNT} CUs "
            f"(fill={cu_fill_ratio:.2%}, total_waves={total_waves})"
        )
    if strategy == "two_stage_split":
        warnings.append(
            "Launch overhead risk: two_stage_split adds a 2nd kernel launch + temporary buffer alloc "
            "(~4-8 us overhead on BW1000; only viable if stage-1 work greatly exceeds launch floor)"
        )
    if not cross_wave_sync:
        warnings.append("Single-wave64 block (threads<=64): avoids cross-wave LDS reduction barrier")

    return {
        "feasible": feasible,
        "m": m,
        "n": n,
        "strategy": strategy,
        "threads": threads,
        "unroll": unroll,
        "split_k": eff_split,
        "tile_cols": tile_cols,
        "grid_blocks": grid_blocks,
        "waves_per_block": waves_per_block,
        "total_waves": total_waves,
        "cu_fill_ratio": cu_fill_ratio,
        "lds_bytes": lds_bytes,
        "cross_wave_sync": cross_wave_sync,
        "launch_count": launch_count,
        "k_iters_per_block": k_iters_per_block,
        "est_max_blocks_per_cu": est_max_blocks_per_cu,
        "warnings": warnings,
    }
