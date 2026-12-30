"""BW1000 (gfx936) static ISA analyzer, hipprof triple-PMC parser, and parent-candidate diff builder.

Grounded strictly in verified BW1000 (gfx936, DTK 25.04.2) hardware facts:
- 80 CUs, 4 SIMDs/CU, Wave64, 64 KiB LDS/CU, AGPR=0 (v_mmac uses VGPRs directly).
- Dynamic occupancy and DRAM byte counters remain explicitly None (unknown) when unavailable.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

VGPR_OCCUPANCY_LADDER: tuple[tuple[int, int], ...] = (
    (24, 40),
    (32, 32),
    (40, 24),
    (48, 20),
    (64, 16),
    (84, 12),
    (128, 8),
    (256, 4),
)

NOISE_KERNEL_SUBSTRINGS = (
    "distribution_elementwise",
    "Philox",
    "vectorized_elementwise",
    "unrolled_elementwise",
    "fill_kernel",
)


def estimate_gfx936_waves_per_cu(
    vgpr_count: int,
    sgpr_count: int,
    block_threads: int,
    lds_bytes: int,
) -> dict[str, Any]:
    """Compute theoretical max active waves/CU on gfx936 and identify the dominant limiter."""
    threads = max(64, int(block_threads))
    waves_per_block = max(1, (threads + 63) // 64)

    vgpr_waves = 4
    if vgpr_count <= 0:
        vgpr_waves = 40
    else:
        for max_v, w in VGPR_OCCUPANCY_LADDER:
            if vgpr_count <= max_v:
                vgpr_waves = w
                break

    if sgpr_count <= 0:
        sgpr_waves = 40
    else:
        alloc_sgpr = int(math.ceil(sgpr_count / 8.0) * 8)
        sgpr_waves = min(10, 800 // max(1, alloc_sgpr)) * 4

    if lds_bytes <= 0:
        lds_waves = 40
    else:
        max_blocks_by_lds = 65536 // max(1, int(lds_bytes))
        lds_waves = min(40, max_blocks_by_lds * waves_per_block)

    thread_cap_waves = min(40, (40 // waves_per_block) * waves_per_block)
    effective = min(vgpr_waves, sgpr_waves, lds_waves, thread_cap_waves)

    if effective == lds_waves and lds_waves < min(vgpr_waves, sgpr_waves, 40):
        limiter = "lds_limited"
    elif effective == vgpr_waves and vgpr_waves < 40:
        limiter = "vgpr_limited"
    elif effective == sgpr_waves and sgpr_waves < 40:
        limiter = "sgpr_limited"
    else:
        limiter = "thread_cap"

    return {
        "estimated_max_waves_per_cu": int(effective),
        "vgpr_limit_waves": int(vgpr_waves),
        "sgpr_limit_waves": int(sgpr_waves),
        "lds_limit_waves": int(lds_waves),
        "occupancy_limiter": limiter,
        "source": "static_gfx936_model",
    }


def _match_int_patterns(text: str, patterns: tuple[str, ...]) -> int:
    for pat in patterns:
        m = re.search(pat, text, re.MULTILINE)
        if m:
            return int(m.group(1))
    return 0


def analyze_gfx936_assembly(
    asm_text: str,
    *,
    block_threads: int = 256,
    dynamic_lds_bytes: int = 0,
    is_matmul: bool = False,
) -> dict[str, Any]:
    """Extract the 8 high-signal static ISA and resource facts from gfx936 assembly."""
    vgpr = _match_int_patterns(
        asm_text,
        (
            r"\.amdhsa_next_free_vgpr\s+(\d+)",
            r"\.vgpr_count:\s*(\d+)",
            r";\s*NumVgprs:\s*(\d+)",
        ),
    )
    sgpr = _match_int_patterns(
        asm_text,
        (
            r"\.amdhsa_next_free_sgpr\s+(\d+)",
            r"\.sgpr_count:\s*(\d+)",
            r";\s*NumSgprs:\s*(\d+)",
        ),
    )
    scratch = _match_int_patterns(
        asm_text,
        (
            r"\.amdhsa_private_segment_fixed_size\s+(\d+)",
            r"\.private_segment_fixed_size:\s*(\d+)",
            r";\s*ScratchSize:\s*(\d+)",
        ),
    )
    lds_patterns = (
        r"\.amdhsa_group_segment_fixed_size\s+(\d+)",
        r"\.group_segment_fixed_size:\s*(\d+)",
        r";\s*LDSByteSize:\s*(\d+)",
    )
    observed_static_lds = next((int(match.group(1)) for pattern in lds_patterns
                                if (match := re.search(pattern, asm_text))), None)
    lds_static = observed_static_lds if observed_static_lds is not None else 0
    vgpr_spill_cnt = _match_int_patterns(asm_text, (r"\.vgpr_spill_count:\s*(\d+)",))

    gload_x4 = len(re.findall(r"\b(?:global|buffer|flat)_load_dwordx4\b", asm_text))
    gload_x2 = len(re.findall(r"\b(?:global|buffer|flat)_load_dwordx2\b", asm_text))
    gload_x1 = len(re.findall(r"\b(?:global|buffer|flat)_load_dword\b", asm_text))
    gload_16 = len(re.findall(r"\b(?:global|buffer|flat)_load_(?:u|s)?short\b", asm_text))
    gload_total = gload_x4 + gload_x2 + gload_x1 + gload_16

    gstore_x4 = len(re.findall(r"\b(?:global|buffer|flat)_store_dwordx4\b", asm_text))
    gstore_narrow = len(re.findall(r"\b(?:global|buffer|flat)_store_(?:dwordx2|dword|short)\b", asm_text))
    gstore_total = gstore_x4 + gstore_narrow

    lds_read_128 = len(re.findall(r"\bds_read_b128\b", asm_text))
    lds_read_64 = len(re.findall(r"\bds_read_b64\b", asm_text))
    lds_read_32 = len(re.findall(r"\bds_read_b32\b", asm_text))
    lds_read_16 = len(re.findall(r"\bds_read_(?:u|i)16\b", asm_text))
    lds_read_other = len(re.findall(r"\bds_read_b96\b", asm_text)) + lds_read_32 + lds_read_16
    lds_read_total = lds_read_128 + lds_read_64 + lds_read_other

    lds_write_128 = len(re.findall(r"\bds_write_b128\b", asm_text))
    lds_write_64 = len(re.findall(r"\bds_write_b64\b", asm_text))
    lds_write_other = len(re.findall(r"\bds_write_(?:b32|b16|b96)\b", asm_text))
    lds_write_total = lds_write_128 + lds_write_64 + lds_write_other

    v_mmac_f16_count = len(re.findall(r"\bv_mmac_f32_16x16x16_f16\b", asm_text))
    v_mmac_f32_count = len(re.findall(r"\bv_mmac_16x16x[48]_f32\b", asm_text))
    v_mmac_count = len(re.findall(r"\bv_mmac_[A-Za-z0-9_]+\b", asm_text))
    sfu_op_count = len(re.findall(r"\bv_(?:exp|rcp|rsq|log|sqrt)_f32\b", asm_text))
    wave_shuffle_count = len(re.findall(r"\b(?:ds_swizzle_b32|ds_bpermute_b32|v_permlane|v_readlane_b32)\b", asm_text))
    barrier_count = len(re.findall(r"\bs_barrier\b", asm_text))
    waitcnt_count = len(re.findall(r"\bs_waitcnt\b", asm_text))

    total_lds = lds_static + max(0, int(dynamic_lds_bytes))
    occ = estimate_gfx936_waves_per_cu(vgpr, sgpr, block_threads, total_lds)
    gload_x4_ratio = round(gload_x4 / gload_total, 4) if gload_total > 0 else 0.0
    gstore_x4_ratio = round(gstore_x4 / gstore_total, 4) if gstore_total > 0 else 0.0
    lds_b128_ratio = round((lds_read_128 + lds_write_128) / (lds_read_total + lds_write_total), 4) if (
        lds_read_total + lds_write_total
    ) > 0 else 0.0
    lds_read_vec_ratio = round((lds_read_128 + lds_read_64) / lds_read_total, 4) if lds_read_total > 0 else 0.0

    flags: list[str] = []
    if scratch > 0 or vgpr_spill_cnt > 0:
        flags.append("SCRATCH_SPILL_DETECTED")
    if vgpr > 128:
        flags.append("VGPR_OCCUPANCY_CLIFF_4W")
    if gload_total > 0 and gload_x4 == 0 and gload_16 > 0:
        flags.append("UNVECTORIZED_GLOBAL_LOAD")
    if gstore_total >= 4 and gstore_x4 == 0:
        flags.append("UNVECTORIZED_GLOBAL_STORE")
    if is_matmul and lds_read_16 >= 8 and lds_read_vec_ratio < 0.25:
        flags.append("SCALARIZED_LDS_READ")
    if is_matmul and v_mmac_count == 0:
        flags.append("ZERO_MMAC_IN_MATMUL")

    return {
        "arch": "gfx936",
        "vgpr_count": vgpr,
        "sgpr_count": sgpr,
        "agpr_count": 0,
        "scratch_spill_bytes": scratch,
        "vgpr_spill_count": vgpr_spill_cnt,
        "lds_static_bytes": lds_static,
        "lds_total_bytes": total_lds,
        "lds_bytes": total_lds if observed_static_lds is not None else None,
        "estimated_max_waves_per_cu": occ["estimated_max_waves_per_cu"],
        "occupancy_limiter": occ["occupancy_limiter"],
        "global_load_mix": {"dwordx4": gload_x4, "dwordx2": gload_x2, "dword": gload_x1, "b16": gload_16},
        "global_load_dwordx4_ratio": gload_x4_ratio,
        "global_store_mix": {"dwordx4": gstore_x4, "narrow": gstore_narrow},
        "global_store_dwordx4_ratio": gstore_x4_ratio,
        "lds_read_mix": {"b128": lds_read_128, "b64": lds_read_64, "b32": lds_read_32, "b16": lds_read_16},
        "lds_read_vec_ratio": lds_read_vec_ratio,
        "lds_b128_ratio": lds_b128_ratio,
        "v_mmac_f16_count": v_mmac_f16_count,
        "v_mmac_f32_count": v_mmac_f32_count,
        "v_mmac_count": v_mmac_count,
        "sfu_op_count": sfu_op_count,
        "wave_shuffle_count": wave_shuffle_count,
        "s_barrier_count": barrier_count,
        "s_waitcnt_count": waitcnt_count,
        "isa_flags": flags,
    }


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(val))
    return float(m.group(0)) if m else None


def _parse_int(val: str | None) -> int | None:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def _parse_pmc_blocks(text: str) -> list[dict[str, str]]:
    blocks = (text or "").split("kernel-name:")
    seen: dict[str, dict[str, str]] = {}
    for blk in blocks[1:]:
        lines = blk.splitlines()
        if not lines:
            continue
        kname = lines[0].strip().strip('"')
        if any(bad in kname for bad in NOISE_KERNEL_SUBSTRINGS):
            continue
        fields: dict[str, str] = {"kernel_name": kname}
        for line in lines[1:]:
            m = re.match(r"^\s*([A-Za-z0-9 _-]+?)\s{2,}(.+?)\s*$", line)
            if m:
                fields[m.group(1).strip()] = m.group(2).strip()
        seen[kname] = fields
    return list(seen.values())


def parse_hipprof_triple_pmc(
    pmc_text: str,
    pmc_read_text: str = "",
    pmc_write_text: str = "",
    *,
    logical_read_bytes: int | None = None,
    logical_write_bytes: int | None = None,
) -> dict[str, Any]:
    """Parse BW1000 hipprof --pmc / --pmc-read / --pmc-write output into a compact 9-metric card."""
    base_list = _parse_pmc_blocks(pmc_text)
    read_map = {k["kernel_name"]: k for k in _parse_pmc_blocks(pmc_read_text)}
    write_map = {k["kernel_name"]: k for k in _parse_pmc_blocks(pmc_write_text)}

    kernels: list[dict[str, Any]] = []
    for rec in base_list:
        kname = rec["kernel_name"]
        r_rec = read_map.get(kname, {})
        w_rec = write_map.get(kname, {})

        ktime_s = _parse_float(rec.get("kernel time"))
        ktime_us = round(ktime_s * 1e6, 3) if ktime_s is not None else None
        grid_threads = _parse_int(rec.get("grid size"))
        wg_size = _parse_int(rec.get("work group size"))
        grid_blocks = (grid_threads // wg_size) if (grid_threads and wg_size) else None

        l2_read_kb = _parse_float(r_rec.get("size of L2 cache read"))
        l2_read_req = _parse_float(r_rec.get("number of L2 cache read requests"))
        l2_write_kb = _parse_float(w_rec.get("size of L2 cache write"))
        l2_write_req = _parse_float(w_rec.get("number of L2 cache write requests"))

        l2_read_amp = (
            round((l2_read_kb * 1024.0) / logical_read_bytes, 3)
            if (l2_read_kb is not None and logical_read_bytes and logical_read_bytes > 0)
            else None
        )
        l2_write_amp = (
            round((l2_write_kb * 1024.0) / logical_write_bytes, 3)
            if (l2_write_kb is not None and logical_write_bytes and logical_write_bytes > 0)
            else None
        )

        kernels.append({
            "kernel_name": kname,
            "kernel_time_us": ktime_us,
            "grid_blocks": grid_blocks,
            "workgroup_size": wg_size,
            "l1_active_pct": round(_parse_float(rec.get("L1 cache unit is active")) or 0.0, 3),
            "l1_stall_pct": round(_parse_float(rec.get("L1 cache unit is stalled")) or 0.0, 3),
            "l2_hit_pct": round(_parse_float(rec.get("L2 cache hit rate")) or 0.0, 3),
            "l2_read_kb": round(l2_read_kb, 2) if l2_read_kb is not None else None,
            "l2_read_requests": int(round(l2_read_req)) if l2_read_req is not None else None,
            "l2_read_amplification": l2_read_amp,
            "l2_write_kb": round(l2_write_kb, 2) if l2_write_kb is not None else None,
            "l2_write_requests": int(round(l2_write_req)) if l2_write_req is not None else None,
            "l2_write_amplification": l2_write_amp,
        })

    return {
        "kernels": kernels,
        "dynamic_unknown": {
            "measured_occupancy": None,
            "measured_dram_bytes": None,
            "per_reason_stall_breakdown": None,
        },
    }


def _delta(cand: Mapping[str, Any] | None, parent: Mapping[str, Any] | None, key: str) -> float | int | None:
    if not cand or not parent:
        return None
    a, b = cand.get(key), parent.get(key)
    if a is None or b is None:
        return None
    if isinstance(a, int) and isinstance(b, int):
        return a - b
    return round(float(a) - float(b), 4)


def build_parent_candidate_diff(
    parent_isa: Mapping[str, Any] | None,
    cand_isa: Mapping[str, Any] | None,
    parent_pmc: Mapping[str, Any] | None,
    cand_pmc: Mapping[str, Any] | None,
    *,
    paired_speedups: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a compact causal Parent->Candidate differential card for the Judge Agent."""
    p_kern = (parent_pmc or {}).get("kernels", [None])[0] if parent_pmc and parent_pmc.get("kernels") else None
    c_kern = (cand_pmc or {}).get("kernels", [None])[0] if cand_pmc and cand_pmc.get("kernels") else None
    return {
        "isa_diff": {
            "vgpr_delta": _delta(cand_isa, parent_isa, "vgpr_count"),
            "sgpr_delta": _delta(cand_isa, parent_isa, "sgpr_count"),
            "spill_bytes_delta": _delta(cand_isa, parent_isa, "scratch_spill_bytes"),
            "waves_per_cu_delta": _delta(cand_isa, parent_isa, "estimated_max_waves_per_cu"),
            "dwordx4_ratio_delta": _delta(cand_isa, parent_isa, "global_load_dwordx4_ratio"),
            "lds_read_vec_ratio_delta": _delta(cand_isa, parent_isa, "lds_read_vec_ratio"),
            "v_mmac_delta": _delta(cand_isa, parent_isa, "v_mmac_count"),
            "v_mmac_f16_delta": _delta(cand_isa, parent_isa, "v_mmac_f16_count"),
            "v_mmac_f32_delta": _delta(cand_isa, parent_isa, "v_mmac_f32_count"),
            "sfu_op_delta": _delta(cand_isa, parent_isa, "sfu_op_count"),
            "s_barrier_delta": _delta(cand_isa, parent_isa, "s_barrier_count"),
            "lds_total_bytes_delta": _delta(cand_isa, parent_isa, "lds_total_bytes"),
            "store_dwordx4_ratio_delta": _delta(cand_isa, parent_isa, "global_store_dwordx4_ratio"),
            "s_waitcnt_delta": _delta(cand_isa, parent_isa, "s_waitcnt_count"),
            "flags_added": sorted(set((cand_isa or {}).get("isa_flags") or ()) - set((parent_isa or {}).get("isa_flags") or ())),
            "flags_removed": sorted(set((parent_isa or {}).get("isa_flags") or ()) - set((cand_isa or {}).get("isa_flags") or ())),
            "candidate_isa_flags": list((cand_isa or {}).get("isa_flags", [])),
        },
        "pmc_diff": {
            "kernel_time_us_delta": _delta(c_kern, p_kern, "kernel_time_us"),
            "l1_stall_pct_delta": _delta(c_kern, p_kern, "l1_stall_pct"),
            "l2_hit_pct_delta": _delta(c_kern, p_kern, "l2_hit_pct"),
            "l2_read_amp_delta": _delta(c_kern, p_kern, "l2_read_amplification"),
            "l2_write_amp_delta": _delta(c_kern, p_kern, "l2_write_amplification"),
        },
        "paired_speedups": dict(paired_speedups) if paired_speedups else {},
    }
