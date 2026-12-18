"""Roofline & library headroom router for BW1000 (gfx936).

Decides BEFORE optimization whether a target shape is near its physical hardware
ceiling (lightweight dispatch/tuning) or has substantial headroom requiring genuine
algorithmic / source-level kernel rewriting (e.g., Split-K, Stream-K, Ping-Pong).
"""
from __future__ import annotations

from typing import Any

# Conservative BW1000 (gfx936) reference ceilings observed on HCU4 (0000:86:00.0):
# - HBM streaming copy ceiling: ~1350 GB/s (effective bandwidth verified via ReduceSum 1323 GB/s)
# - FP16->FP32 MMAC library reference ceiling: ~300 TFLOP/s (observed ~294 TFLOP/s on 2048^3 torch.mm)
BW1000_HBM_CEILING_GBPS = 1350.0
BW1000_MMAC_REF_TFLOPS = 300.0
BW1000_CUS = 80


def analyze_roofline_headroom(
    *,
    operator_kind: str,
    dims: tuple[int, ...],
    current_us: float,
    library_us: float | None = None,
    grid_blocks: int | None = None,
    lds_bank_conflict_pct: float | None = None,
    vgpr_count: int | None = None,
    l1_stall_pct: float | None = None,
    l2_read_amplification: float | None = None,
    isa_flags: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Roofline & library headroom and route between tuning vs algorithm rewrite."""
    cur_us = max(float(current_us), 1e-3)
    op = str(operator_kind).lower()

    if op == "matmul":
        if len(dims) != 3:
            raise ValueError(f"matmul requires (m, k, n), got {dims}")
        m, k, n = (int(dims[0]), int(dims[1]), int(dims[2]))
        flops = 2.0 * m * k * n
        logical_bytes = 2.0 * (m * k + k * n + m * n)
        achieved_tflops = flops / (cur_us * 1e-6) / 1e12
        achieved_gbps = logical_bytes / (cur_us * 1e-6) / 1e9
        compute_floor_us = flops / (BW1000_MMAC_REF_TFLOPS * 1e12) * 1e6
        mem_floor_us = logical_bytes / (BW1000_HBM_CEILING_GBPS * 1e9) * 1e6
        roofline_floor_us = max(compute_floor_us, mem_floor_us, 4.0)
        regime = "compute_bound" if compute_floor_us >= mem_floor_us else "memory_bound"
    elif op == "reduce_sum":
        if len(dims) != 2:
            raise ValueError(f"reduce_sum requires (m, n), got {dims}")
        m, n = (int(dims[0]), int(dims[1]))
        flops = float(m * max(n - 1, 1))
        logical_bytes = 4.0 * m * (n + 1)
        achieved_tflops = flops / (cur_us * 1e-6) / 1e12
        achieved_gbps = logical_bytes / (cur_us * 1e-6) / 1e9
        roofline_floor_us = max(logical_bytes / (BW1000_HBM_CEILING_GBPS * 1e9) * 1e6, 4.0)
        regime = "memory_bound"
    else:
        raise ValueError(f"Unsupported operator_kind: {operator_kind!r}")

    gap_to_roofline = round(cur_us / roofline_floor_us, 3)
    gap_to_library = round(cur_us / max(float(library_us), 1e-3), 3) if library_us else None
    effective_gap = max(gap_to_roofline, gap_to_library or 0.0)

    if effective_gap >= 1.5:
        mode = "ALGO_REWRITE_REQUIRED"
    elif effective_gap >= 1.15:
        mode = "PARAM_OR_DISPATCH_TUNE"
    else:
        mode = "NEAR_PHYSICAL_CEILING"

    tags: list[str] = []
    reasons: list[str] = []
    flags = list(isa_flags or [])

    if op == "matmul":
        m, k, n = (int(dims[0]), int(dims[1]), int(dims[2]))
        if grid_blocks is not None and grid_blocks < BW1000_CUS and k >= 512:
            tags.append("split_k_gemm")
            tags.append("stream_k_persistent")
            reasons.append(
                f"CU underfill ({grid_blocks} blocks < {BW1000_CUS} CUs) with deep K={k}: "
                "pure tile tuning cannot saturate 80 CUs; parallelize along K via Split-K/Stream-K."
            )
        if lds_bank_conflict_pct is not None and lds_bank_conflict_pct >= 5.0:
            tags.append("lds_xor_swizzle_write_read")
            reasons.append(f"LDS bank conflict={lds_bank_conflict_pct:.2f}% stalls LDS issue pipeline.")
        if any("NARROW_16B_LDS" in f or "SCALAR_16B_C_STORE" in f for f in flags):
            tags.append("warp_shuffle_epilogue")
            reasons.append("16-bit narrow LDS writes or scalar C stores detected in ISA.")
        if any("LOW_CU_RESIDENCY_1_BLK" in f for f in flags):
            tags.append("hip_primitives_header")
            reasons.append("1 block/CU residency stalls CU on global/barrier waits; switch to 256T 2-blk/CU + hip_primitives.cuh.")
        if effective_gap >= 1.5 and (grid_blocks is None or grid_blocks >= BW1000_CUS):
            tags.append("hip_primitives_header")
            tags.append("gfx9_mmac_pingpong_sched")
            reasons.append(
                f"Large {effective_gap:.2f}x gap vs library/roofline despite filling 80 CUs: "
                "overlap global/LDS loads with v_mmac via register Ping-Pong + sched_barrier + larger tile/unroll."
            )
        if l2_read_amplification is not None and l2_read_amplification > 1.25:
            tags.append("cta_l2_swizzle")
            reasons.append(f"L2 read amplification={l2_read_amplification:.3f}x indicates redundant A/B fetches.")
    elif op == "reduce_sum":
        m, n = (int(dims[0]), int(dims[1]))
        if m >= 320 and n <= 512:
            tags.append("multirow_wave_mlp")
            reasons.append("Tall-narrow matrix suffers 1-wave workgroup scheduling overhead; pack multiple rows per block/wave.")
        if effective_gap < 1.15:
            reasons.append(f"Already at {achieved_gbps:.1f} GB/s (~{achieved_gbps/BW1000_HBM_CEILING_GBPS*100:.0f}% of HBM ceiling).")

    # Deduplicate preserving order
    seen: set[str] = set()
    ordered_tags = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            ordered_tags.append(t)

    return {
        "operator_kind": op,
        "dims": list(dims),
        "regime": regime,
        "current_us": round(cur_us, 3),
        "library_us": round(float(library_us), 3) if library_us is not None else None,
        "estimated_roofline_us": round(roofline_floor_us, 3),
        "achieved_tflops": round(achieved_tflops, 2),
        "achieved_gbps": round(achieved_gbps, 1),
        "gap_to_roofline": gap_to_roofline,
        "gap_to_library": gap_to_library,
        "route_mode": mode,
        "recommended_pattern_tags": ordered_tags[:4],
        "reasons": reasons[:3],
        "note": "estimated_roofline_us uses HCU4 empirical ceilings (1350 GB/s, 300 TF); never treat as measured DRAM bytes.",
    }
