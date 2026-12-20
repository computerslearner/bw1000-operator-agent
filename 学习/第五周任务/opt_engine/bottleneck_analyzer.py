"""Hardware-grounded bottleneck diagnostic engine for BW1000 (gfx936).

Translates raw hipprof PMC counters, compiled HIP audit counts, and wall/kernel
timing into actionable bottleneck classifications and optimization prescriptions.

BW1000 (gfx936) static hardware limits:
- 80 CUs, wave64 (64 threads/wave)
- 65,536 B (64 KiB) LDS per block and per CU
- 1,024 max threads per block, 2,560 max threads (40 waves) per CU
- 4 SIMDs per CU, 65,536 VGPRs per SIMD (256 VGPRs max/thread; occupancy steps by VGPR granule=4/8)
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from .gfx936_microarch import estimate_sgpr_max_waves_per_cu

BW1000_CU_COUNT = 80
BW1000_WAVE_SIZE = 64
BW1000_MAX_WAVES_PER_CU = 40
BW1000_MAX_WAVES_PER_SIMD = 10
BW1000_SIMDS_PER_CU = 4
BW1000_VGPRS_PER_SIMD_THREADS = 256 * 10  # 2560 VGPRs per lane across waves? Wait: GCN/CDNA SIMD has 256 VGPRs * 4 waves = 1024? Let's model accurately.
# On gfx90a/gfx936 (4 SIMDs/CU, 256 VGPRs per wave @ 4 waves/SIMD = 1024 VGPRs/lane/SIMD => 4*64*1024 = 256 KiB/SIMD? No:
# Specifically on gfx906/gfx908/gfx936: 196,608 regs/block recorded in hardware snapshot (256 KiB VGPR file / CU = 65,536 x 32-bit regs / CU?
# Wait: 4 SIMDs x 256 VGPRs x 64 lanes = 65,536 regs = 256 KiB total VGPR file per CU (1024 regs per lane across 4 SIMDs -> 256 regs per lane per SIMD).
# Check: If 1 SIMD has 256 VGPRs per lane (total 256 * 64 = 16,384 regs per SIMD, 4 SIMDs = 65,536 regs = 256 KiB/CU):
#   - 256 VGPRs/thread -> 1 wave/SIMD -> 4 waves/CU (256 threads/CU -> 1 block of 256 threads/CU!)
#   - 128 VGPRs/thread -> 2 waves/SIMD -> 8 waves/CU (512 threads/CU -> 2 blocks of 256 threads/CU!)
#   - 64 VGPRs/thread  -> 4 waves/SIMD -> 16 waves/CU (1024 threads/CU -> 4 blocks of 256 threads/CU!)
#   - 32 VGPRs/thread  -> 8 waves/SIMD -> 32 waves/CU
#   - <=24 VGPRs/thread -> 10 waves/SIMD -> 40 waves/CU (2560 threads/CU!)
# This matches BW1000 hardware snapshot max_threads_per_cu=2560 (40 waves/CU) AND MMAC C1 (224 VGPR -> 1 wave/SIMD = 4 waves/CU -> ALU=25.6%)!
BW1000_VGPRS_PER_LANE_PER_SIMD = 256
BW1000_MAX_LDS_PER_CU = 65536


def estimate_vgpr_max_waves_per_cu(vgpr_count: int) -> int:
    """Compute theoretical max active waves per CU limited by VGPR usage on gfx936."""
    if vgpr_count <= 0:
        return BW1000_MAX_WAVES_PER_CU
    # Hardware allocates VGPRs in granules of 4 on gfx9
    granule = 4
    alloc_vgpr = int(math.ceil(vgpr_count / granule) * granule)
    waves_per_simd = min(BW1000_MAX_WAVES_PER_SIMD, BW1000_VGPRS_PER_LANE_PER_SIMD // alloc_vgpr)
    return max(0, waves_per_simd * BW1000_SIMDS_PER_CU)


def estimate_lds_max_waves_per_cu(lds_bytes: int, workgroup_size: int) -> int:
    """Compute theoretical max active waves per CU limited by LDS usage on gfx936."""
    waves_per_wg = max(1, math.ceil(max(1, workgroup_size) / BW1000_WAVE_SIZE))
    if lds_bytes <= 0:
        return BW1000_MAX_WAVES_PER_CU
    max_wg = BW1000_MAX_LDS_PER_CU // lds_bytes
    return min(BW1000_MAX_WAVES_PER_CU, max_wg * waves_per_wg)


def analyze_kernel_bottleneck(
    *,
    operator_kind: str,
    wall_us: float,
    kernel_us: float | None = None,
    grid_blocks: int | None = None,
    workgroup_size: int | None = None,
    vgpr_count: int | None = None,
    sgpr_count: int | None = None,
    lds_bytes: int | None = None,
    scratch_bytes: int | None = None,
    alu_pct: float | None = None,
    lds_bank_conflict_pct: float | None = None,
    l1_stall_pct: float | None = None,
    l2_hit_pct: float | None = None,
    l2_read_amplification: float | None = None,
    global_vec_loads: int | None = None,
    allreduce_count: int | None = None,
    mmac_call_count: int | None = None,
    isa_summary: Mapping[str, Any] | None = None,
    pure_tilelang: bool = False,
    elements_per_block: int | None = None,
) -> dict[str, Any]:
    """Classify primary & secondary bottlenecks and emit concrete engineering actions.

    Strictly separates static theoretical occupancy limits (`theoretical_max_waves_per_cu`)
    from unmeasured runtime occupancy (never claims `measured_occupancy`).
    """
    bottlenecks: list[dict[str, Any]] = []
    prescriptions: list[str] = []
    forbidden_actions: list[str] = []

    kernel_wall_ratio = (kernel_us / wall_us) if (kernel_us is not None and wall_us > 0) else None
    wg = int(workgroup_size or 256)
    waves_per_wg = max(1, math.ceil(wg / BW1000_WAVE_SIZE))

    vgpr_waves = estimate_vgpr_max_waves_per_cu(int(vgpr_count)) if vgpr_count is not None else None
    sgpr_waves = estimate_sgpr_max_waves_per_cu(int(sgpr_count)) if sgpr_count is not None else None
    lds_waves = estimate_lds_max_waves_per_cu(int(lds_bytes), wg) if lds_bytes is not None else None
    thread_waves = (BW1000_MAX_WAVES_PER_CU // waves_per_wg) * waves_per_wg

    candidates_waves = [w for w in (vgpr_waves, sgpr_waves, lds_waves, thread_waves) if w is not None]
    theo_max_waves_per_cu = min(candidates_waves) if candidates_waves else None
    theo_max_blocks_per_cu = (theo_max_waves_per_cu // waves_per_wg) if theo_max_waves_per_cu is not None else None

    occupancy_limiter = "unknown"
    if theo_max_waves_per_cu is not None:
        limiters = []
        if vgpr_waves is not None and vgpr_waves == theo_max_waves_per_cu and vgpr_waves < thread_waves:
            limiters.append("vgpr")
        if sgpr_waves is not None and sgpr_waves == theo_max_waves_per_cu and sgpr_waves < thread_waves:
            limiters.append("sgpr")
        if lds_waves is not None and lds_waves == theo_max_waves_per_cu and lds_waves < thread_waves:
            limiters.append("lds")
        occupancy_limiter = "_and_".join(limiters) if limiters else "threads_or_max_waves"

    # 1. Scratch spill check (highest severity)
    if scratch_bytes is not None and scratch_bytes > 0:
        bottlenecks.append({
            "code": "REGISTER_SPILL",
            "severity": "critical",
            "evidence": f"scratch_bytes={scratch_bytes} > 0 (VGPR={vgpr_count})",
        })
        prescriptions.append("Reduce tile size, num_stages, or accumulator width to eliminate register spill to scratch memory.")

    # 2. Launch / allocation floor bound (crucial for short kernels like ReduceSum R05/R07)
    if kernel_wall_ratio is not None and (kernel_wall_ratio < 0.55 or wall_us < 15.0):
        bottlenecks.append({
            "code": "LAUNCH_OR_ALLOC_BOUND",
            "severity": "critical",
            "evidence": f"wall_us={wall_us:.2f}, kernel_us={kernel_us:.2f}, kernel/wall={kernel_wall_ratio:.2%}",
        })
        forbidden_actions.append("DO NOT add multi-stage split-K or extra kernel launches (2nd launch adds ~4-6 us floor).")
        forbidden_actions.append("DO NOT wrap single-kernel dispatch in extra Python callable/class layers (~1.5-2 us overhead).")
        if pure_tilelang:
            prescriptions.append(
                "Keep single-kernel TileLang path (avoid 2-stage split); reduce per-block loop latency via branch-free T.copy vectorization or multi-row merge if grid >> 80."
            )
        else:
            prescriptions.append(
                "Use zero-wrapper C++/HIP binding (HIP-Direct backend) to minimize host dispatch overhead, "
                "or benchmark on bandwidth-heavy shapes (wall >= 50 us) to isolate kernel-level gains."
            )

    # 2b. Excess tiny blocks on tall-narrow reductions (e.g. 8192x128 or 32768x256)
    if (
        operator_kind == "reduce_sum"
        and grid_blocks is not None
        and grid_blocks >= BW1000_CU_COUNT * 8
        and elements_per_block is not None
        and elements_per_block <= 512
    ):
        bottlenecks.append({
            "code": "TINY_BLOCK_SCHEDULING_OVERHEAD",
            "severity": "critical",
            "evidence": f"grid_blocks={grid_blocks} ({grid_blocks / BW1000_CU_COUNT:.1f} blk/CU) with only {elements_per_block} elements/block",
        })
        prescriptions.append(
            "Merge multiple rows per block in TileLang (e.g. rows_per_block=4/8/16 with 2D T.Parallel and dim=1 T.reduce_sum) to cut block-launch & barrier overhead while keeping grid >= 80 CUs."
        )

    # 3. CU underfill check
    if grid_blocks is not None and grid_blocks < BW1000_CU_COUNT:
        cu_fill = grid_blocks / BW1000_CU_COUNT
        bottlenecks.append({
            "code": "CU_UNDERFILL",
            "severity": "high" if (kernel_wall_ratio is None or kernel_wall_ratio >= 0.55) else "medium",
            "evidence": f"grid_blocks={grid_blocks} < {BW1000_CU_COUNT} CUs ({cu_fill:.1%} fill)",
        })
        if operator_kind == "matmul":
            prescriptions.append("Use smaller M/N output tile on this shape regime (e.g. 64x64 or 128x64) or split-K if kernel_us >> 20 us.")
        else:
            prescriptions.append("Only apply multi-block split-K when single-stage kernel_us >> 15 us; otherwise increase threads/block within 1 launch.")

    # 4. VGPR occupancy bound (critical for MMAC C1: VGPR=224 -> 4 waves/CU = 1 block/CU!)
    if vgpr_waves is not None and vgpr_waves <= 4 and (kernel_wall_ratio is None or kernel_wall_ratio >= 0.55):
        bottlenecks.append({
            "code": "VGPR_OCCUPANCY_BOUND",
            "severity": "high",
            "evidence": f"VGPR={vgpr_count} caps theoretical residency to {vgpr_waves} waves/CU ({theo_max_blocks_per_cu} block/CU), ALU={alu_pct}%",
        })
        forbidden_actions.append("DO NOT widen output tile or increase num_stages while VGPR > 192 (will spill or stay at 1 block/CU).")
        if pure_tilelang:
            prescriptions.append(
                "Reduce VGPR <= 128 in TileLang (doubles residency from 4 -> 8 waves/CU) via tile_m/tile_n/tile_k tuning, "
                "threads=128/256, or policy=T.GemmWarpPolicy.Square/FullRow/FullCol."
            )
        else:
            prescriptions.append(
                "Reduce VGPR <= 128 (doubles residency from 4 -> 8 waves/CU) via WarpPolicy / smaller per-thread fragment / "
                "more threads per block (e.g., 512 threads for 128x256), or use HIP-Direct explicit register-scheduled MMAC."
            )

    # 5. LDS residency bound
    if lds_waves is not None and lds_waves <= 8 and occupancy_limiter in ("lds", "vgpr_and_lds_tied"):
        bottlenecks.append({
            "code": "LDS_RESIDENCY_BOUND",
            "severity": "high",
            "evidence": f"LDS={lds_bytes} B caps theoretical residency to {lds_waves} waves/CU",
        })
        prescriptions.append("Reduce LDS footprint (e.g. shrink tile_k when pipelining, or use single-side staging) to restore >= 4 blocks/CU.")

    # 6. LDS bank conflict
    if lds_bank_conflict_pct is not None and lds_bank_conflict_pct >= 5.0:
        bottlenecks.append({
            "code": "LDS_BANK_CONFLICT",
            "severity": "medium",
            "evidence": f"lds_bank_conflict={lds_bank_conflict_pct:.2f}% >= 5%",
        })
        prescriptions.append("Apply swizzled LDS layout (make_swizzled_layout or XOR-padded HIP LDS indexing).")

    # 7. L1 stall / L2 reuse bound (e.g. MMAC 2048^3 L1 stall 18.64%)
    if l1_stall_pct is not None and l1_stall_pct >= 10.0:
        bottlenecks.append({
            "code": "L1_STALL_OR_L2_REUSE_BOUND",
            "severity": "high" if l1_stall_pct >= 15.0 else "medium",
            "evidence": f"L1_stall={l1_stall_pct:.2f}%, L2_hit={l2_hit_pct}%",
        })
        if operator_kind == "matmul":
            if pure_tilelang:
                prescriptions.append(
                    "Enable L2 CTA rasterization swizzle (`T.use_swizzle(panel_size=4/8)`), LDS `make_swizzled_layout`, "
                    "or adjust tile/threads to keep VGPR <= 128 and LDS <= 32 KiB."
                )
            else:
                prescriptions.append(
                    "Enable L2 CTA rasterization swizzle (`T.use_swizzle(panel_size=4/8/16)`) to boost L2 reuse across adjacent blocks, "
                    "and decouple memory latency with higher wave occupancy (VGPR <= 128) or HIP-Direct register prefetch."
                )

    # 7b. SGPR pressure, L2 read amplification, and ISA instruction-width checks
    if sgpr_count is not None and sgpr_count > 80:
        bottlenecks.append({
            "code": "HIGH_SGPR_PRESSURE",
            "severity": "medium",
            "evidence": f"SGPR={sgpr_count} > 80 (caps theoretical waves/CU to {sgpr_waves}; gfx936 max ~104/wave)",
        })

    if l2_read_amplification is not None:
        if operator_kind == "matmul" and l2_read_amplification > 10.0:
            bottlenecks.append({
                "code": "L2_REREAD_AMPLIFICATION",
                "severity": "high",
                "evidence": f"measured L2 read amplification={l2_read_amplification:.2f}x logical input bytes",
            })
            prescriptions.append("Widen M/N tile reuse or enable L2 CTA swizzle (panel_size=4/8) to cut redundant A/B L2 reads.")
        elif operator_kind == "reduce_sum" and l2_read_amplification > 1.5:
            bottlenecks.append({
                "code": "L2_REREAD_AMPLIFICATION",
                "severity": "medium",
                "evidence": f"measured L2 read amplification={l2_read_amplification:.2f}x logical input bytes",
            })

    if isinstance(isa_summary, Mapping) and isa_summary.get("status") == "ok":
        lds_r = isa_summary.get("lds_read") or {}
        if lds_r.get("wide_ratio") is not None and float(lds_r["wide_ratio"]) < 0.5 and (lds_r.get("narrow_16b", 0) >= 4):
            bottlenecks.append({
                "code": "SCALAR_LDS_READ_IN_ISA",
                "severity": "high",
                "evidence": f"ISA shows narrow 16b LDS reads ({lds_r.get('narrow_16b')} narrow vs {lds_r.get('wide_64_128b')} wide b64/b128)",
            })
            prescriptions.append("Change LDS operand layout/swizzle so matrix-core operands load via 64-bit ds_read_b64 instead of 16-bit ds_read_u16.")
        gload = isa_summary.get("global_load") or {}
        if gload.get("wide_ratio") is not None and float(gload["wide_ratio"]) == 0.0 and operator_kind == "reduce_sum":
            bottlenecks.append({
                "code": "ISA_ZERO_WIDE_GLOBAL_LOAD",
                "severity": "high",
                "evidence": "ISA assembly has 0 global_load_dwordx4/x2 instructions (100% scalar loads)",
            })

    # 8. Missing vectorization / compiler codegen gap (ReduceSum global_vec_loads == 0)
    if operator_kind == "reduce_sum" and global_vec_loads is not None and global_vec_loads == 0:
        bottlenecks.append({
            "code": "COMPILER_VECTORIZATION_GAP",
            "severity": "high",
            "evidence": "compiled_hip_audit reports global_vec_loads=0 (TileLang emitted scalar float loads)",
        })
        if pure_tilelang:
            prescriptions.append(
                "Split column loop into a branch-free full-tile main loop using T.copy into shared/fragment (enabling wide vector loads) plus a scalar '< n' tail loop."
            )
        else:
            prescriptions.append("Switch to HIP-Direct backend with explicit float4 (128-bit) vectorized global loads and wave64 __shfl_xor reduction.")

    if operator_kind == "reduce_sum" and allreduce_count is not None and allreduce_count > 1:
        bottlenecks.append({
            "code": "REDUNDANT_ALLREDUCE",
            "severity": "high",
            "evidence": f"allreduce_count={allreduce_count} > 1",
        })
        prescriptions.append("Merge per-thread accumulators into a single 1D buffer before ONE block/wave reduction.")

    if operator_kind == "matmul" and mmac_call_count is not None and mmac_call_count == 0:
        bottlenecks.append({
            "code": "MISSING_MATRIX_INTRINSIC",
            "severity": "critical",
            "evidence": "mmac_call_count=0 (fell back to scalar FMA)",
        })
        prescriptions.append("Ensure _GFX936_FP16_MMAC macro and legal 16x16x16 tile alignment so v_mmac_f32_16x16x16_f16 is emitted.")

    severity_rank = {"critical": 3, "high": 2, "medium": 1, "low": 0}
    bottlenecks.sort(key=lambda b: severity_rank.get(b["severity"], 0), reverse=True)
    primary = bottlenecks[0]["code"] if bottlenecks else "BALANCED_OR_NEAR_ROOF"

    return {
        "operator_kind": operator_kind,
        "primary_bottleneck": primary,
        "bottlenecks": bottlenecks,
        "theoretical_limits": {
            "source": "static_hardware_model",
            "vgpr_max_waves_per_cu": vgpr_waves,
            "sgpr_max_waves_per_cu": sgpr_waves,
            "lds_max_waves_per_cu": lds_waves,
            "theoretical_max_waves_per_cu": theo_max_waves_per_cu,
            "theoretical_max_blocks_per_cu": theo_max_blocks_per_cu,
            "occupancy_limiter": occupancy_limiter,
            "agpr_supported": False,
            "measured_occupancy": None,
        },
        "timing_breakdown": {
            "wall_us": round(wall_us, 3),
            "kernel_us": round(kernel_us, 3) if kernel_us is not None else None,
            "kernel_wall_ratio": round(kernel_wall_ratio, 4) if kernel_wall_ratio is not None else None,
        },
        "prescriptions": prescriptions[:3],
        "forbidden_actions": forbidden_actions[:3],
    }


def _fmt_delta(parent_val: Any, cand_val: Any, suffix: str = "") -> str | None:
    if parent_val is None and cand_val is None:
        return None
    return f"{parent_val}{suffix} -> {cand_val}{suffix}"


def diff_parent_vs_candidate(
    *,
    operator_kind: str,
    parent_metrics: Mapping[str, Any],
    cand_metrics: Mapping[str, Any],
    parent_isa: Mapping[str, Any] | None = None,
    cand_isa: Mapping[str, Any] | None = None,
    pure_tilelang: bool = False,
) -> dict[str, Any]:
    """Produce a compact (<1 KB), high-signal parent-vs-candidate hardware diff card.

    Feeds the LLM only the resource-ladder shifts, ISA width shifts, and core PMC
    changes needed to explain causal performance differences and guide the next step.
    """
    p_vgpr = parent_metrics.get("vgpr")
    c_vgpr = cand_metrics.get("vgpr")
    p_sgpr = parent_metrics.get("sgpr")
    c_sgpr = cand_metrics.get("sgpr")
    p_lds = parent_metrics.get("lds_bytes")
    c_lds = cand_metrics.get("lds_bytes")
    c_wg = int(cand_metrics.get("workgroup_size") or parent_metrics.get("workgroup_size") or 256)
    p_wg = int(parent_metrics.get("workgroup_size") or 256)

    p_vw = estimate_vgpr_max_waves_per_cu(int(p_vgpr)) if p_vgpr is not None else None
    c_vw = estimate_vgpr_max_waves_per_cu(int(c_vgpr)) if c_vgpr is not None else None
    p_lw = estimate_lds_max_waves_per_cu(int(p_lds), p_wg) if p_lds is not None else None
    c_lw = estimate_lds_max_waves_per_cu(int(c_lds), c_wg) if c_lds is not None else None

    residency_delta = {
        "vgpr": f"{p_vgpr} ({p_vw}w/CU) -> {c_vgpr} ({c_vw}w/CU)" if (p_vgpr is not None or c_vgpr is not None) else None,
        "sgpr": _fmt_delta(p_sgpr, c_sgpr),
        "agpr": "0 -> 0 (gfx936 accumulates in VGPR)",
        "lds_bytes": f"{p_lds} ({p_lw}w/CU) -> {c_lds} ({c_lw}w/CU)" if (p_lds is not None or c_lds is not None) else None,
        "scratch_bytes": _fmt_delta(parent_metrics.get("scratch_bytes"), cand_metrics.get("scratch_bytes")),
    }

    pmc_delta = {
        k: _fmt_delta(parent_metrics.get(k), cand_metrics.get(k))
        for k in (
            "kernel_us",
            "alu_pct",
            "lds_bank_conflict_pct",
            "l1_stall_pct",
            "l2_hit_pct",
            "l2_read_kb",
            "l2_read_amplification",
            "l2_write_kb",
        )
        if parent_metrics.get(k) is not None or cand_metrics.get(k) is not None
    }

    isa_delta: dict[str, Any] = {}
    if isinstance(cand_isa, Mapping) and cand_isa.get("status") == "ok":
        p_gl = ((parent_isa or {}).get("global_load") or {}).get("wide_ratio")
        c_gl = (cand_isa.get("global_load") or {}).get("wide_ratio")
        p_lr = ((parent_isa or {}).get("lds_read") or {}).get("wide_ratio")
        c_lr = (cand_isa.get("lds_read") or {}).get("wide_ratio")
        isa_delta = {
            "global_load_wide_ratio": _fmt_delta(p_gl, c_gl),
            "lds_read_wide_ratio": _fmt_delta(p_lr, c_lr),
            "v_mmac_count": _fmt_delta((parent_isa or {}).get("v_mmac_count"), cand_isa.get("v_mmac_count")),
            "wave_shfl_count": _fmt_delta((parent_isa or {}).get("wave_shfl_count"), cand_isa.get("wave_shfl_count")),
            "isa_flags": (cand_isa.get("isa_flags") or [])[:2],
        }

    diag = analyze_kernel_bottleneck(
        operator_kind=operator_kind,
        wall_us=float(cand_metrics.get("wall_us") or cand_metrics.get("kernel_us") or 100.0),
        kernel_us=cand_metrics.get("kernel_us"),
        grid_blocks=cand_metrics.get("grid_blocks"),
        workgroup_size=c_wg,
        vgpr_count=c_vgpr,
        sgpr_count=c_sgpr,
        lds_bytes=c_lds,
        scratch_bytes=cand_metrics.get("scratch_bytes"),
        alu_pct=cand_metrics.get("alu_pct"),
        lds_bank_conflict_pct=cand_metrics.get("lds_bank_conflict_pct"),
        l1_stall_pct=cand_metrics.get("l1_stall_pct"),
        l2_hit_pct=cand_metrics.get("l2_hit_pct"),
        l2_read_amplification=cand_metrics.get("l2_read_amplification"),
        isa_summary=cand_isa,
        pure_tilelang=pure_tilelang,
    )

    return {
        "primary_bottleneck": diag["primary_bottleneck"],
        "occupancy_limiter": diag["theoretical_limits"]["occupancy_limiter"],
        "residency_delta": {k: v for k, v in residency_delta.items() if v is not None},
        "pmc_delta": pmc_delta,
        "isa_delta": isa_delta,
        "next_action_hints": diag["prescriptions"][:2],
        "forbidden_actions": diag["forbidden_actions"][:2],
    }
