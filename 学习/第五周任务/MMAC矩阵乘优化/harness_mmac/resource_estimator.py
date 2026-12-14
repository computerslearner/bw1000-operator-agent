"""Pre-launch BW1000 (gfx936) hardware resource estimator for MMAC configurations.

Computes LDS bytes, max resident blocks per CU, CU grid fill, and explicit
risk warnings BEFORE spending compilation or GPU benchmark budget.
"""
from __future__ import annotations

import math
from typing import Any

BW1000_CU = 80
BW1000_LDS_PER_BLOCK = 65536
BW1000_LDS_PER_CU = 65536
BW1000_MAX_THREADS_PER_BLOCK = 1024
BW1000_MAX_THREADS_PER_CU = 2560
BW1000_WAVE_SIZE = 64


def estimate_mmac_resources(
    *,
    m: int,
    k: int,
    n: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    threads: int,
    num_stages: int = 1,
    elem_bytes: int = 2,
    compute_units: int = BW1000_CU,
    lds_per_cu: int = BW1000_LDS_PER_CU,
    max_threads_per_cu: int = BW1000_MAX_THREADS_PER_CU,
) -> dict[str, Any]:
    warnings: list[str] = []
    feasible = True

    if tile_m <= 0 or tile_n <= 0 or tile_k <= 0 or threads <= 0 or num_stages <= 0:
        return {"feasible": False, "warnings": ["non_positive_parameter"]}

    if tile_m % 16 != 0 or tile_n % 16 != 0 or tile_k % 16 != 0:
        feasible = False
        warnings.append("tile_not_multiple_of_16_for_mmac")

    if threads > BW1000_MAX_THREADS_PER_BLOCK or threads % BW1000_WAVE_SIZE != 0:
        feasible = False
        warnings.append("invalid_threads_for_wave64")

    lds_bytes = (tile_m * tile_k + tile_k * tile_n) * elem_bytes * num_stages
    if lds_bytes > BW1000_LDS_PER_BLOCK:
        feasible = False
        warnings.append(f"exceeds_64kib_lds: lds_bytes={lds_bytes} > {BW1000_LDS_PER_BLOCK}")

    max_blocks_by_lds = (lds_per_cu // lds_bytes) if lds_bytes > 0 else 0
    max_blocks_by_threads = max_threads_per_cu // threads
    max_blocks_per_cu = min(max_blocks_by_lds, max_blocks_by_threads)

    grid_m = math.ceil(m / tile_m)
    grid_n = math.ceil(n / tile_n)
    grid_blocks = grid_m * grid_n
    waves = (grid_blocks / (compute_units * max_blocks_per_cu)) if max_blocks_per_cu > 0 else None

    if feasible and num_stages >= 2 and lds_bytes > 16384 and max_blocks_per_cu <= 2:
        warnings.append(
            f"lds_halves_residency: num_stages={num_stages} raises LDS to {lds_bytes} B, capping residency at {max_blocks_per_cu} blocks/CU (consider tile_k=16 to keep LDS<=16 KiB)"
        )

    if feasible and grid_blocks < compute_units:
        warnings.append(
            f"underfills_80_cu: grid_blocks={grid_blocks} < {compute_units} CUs ({compute_units - grid_blocks} CUs idle)"
        )

    # Approximate A/B global memory reuse factor (higher tile_m/tile_n reduces re-reads)
    a_rereads = grid_n
    b_rereads = grid_m

    return {
        "feasible": feasible,
        "dims": [m, k, n],
        "config": {
            "tile_m": tile_m,
            "tile_n": tile_n,
            "tile_k": tile_k,
            "threads": threads,
            "num_stages": num_stages,
        },
        "lds_bytes": lds_bytes,
        "max_blocks_by_lds": max_blocks_by_lds,
        "max_blocks_by_threads": max_blocks_by_threads,
        "max_blocks_per_cu": max_blocks_per_cu,
        "grid": [grid_n, grid_m, 1],
        "grid_blocks": grid_blocks,
        "estimated_waves": round(waves, 2) if waves is not None else None,
        "a_rereads": a_rereads,
        "b_rereads": b_rereads,
        "warnings": warnings,
    }
