"""Verified BW1000 (gfx936) microarchitecture specification card.

Provides a compact, high-signal hardware model grounded in real BW1000 HCU4
(DTK 25.04.2) measurements and `hipcc -S --offload-arch=gfx936` assembly proofs.
Designed to be injected ONCE during `inspect_hardware_and_parent` without
flooding the LLM context.
"""
from __future__ import annotations

import math
from typing import Any

GFX936_MICROARCH: dict[str, Any] = {
    "arch": "gfx936",
    "product": "BW1000_H",
    "compute_units": 80,
    "simds_per_cu": 4,
    "wavefront_size": 64,
    "max_threads_per_block": 1024,
    "max_waves_per_cu": 40,
    "max_waves_per_simd": 10,
    "lds_bytes_per_block": 65536,
    "lds_bytes_per_cu": 65536,
    "lds_banks": 32,
    "cache_line_bytes": 64,
    "vgpr_file": {
        "vgprs_per_lane_per_simd": 256,
        "granule": 4,
        "max_per_thread": 256,
        "occupancy_ladder_waves_per_cu": [
            {"max_vgpr": 24, "waves_per_cu": 40},
            {"max_vgpr": 32, "waves_per_cu": 32},
            {"max_vgpr": 40, "waves_per_cu": 24},
            {"max_vgpr": 48, "waves_per_cu": 20},
            {"max_vgpr": 64, "waves_per_cu": 16},
            {"max_vgpr": 84, "waves_per_cu": 12},
            {"max_vgpr": 128, "waves_per_cu": 8},
            {"max_vgpr": 256, "waves_per_cu": 4},
        ],
    },
    "sgpr_file": {
        "sgprs_per_simd": 800,
        "granule": 8,
        "max_per_wave": 104,
        "safe_threshold_no_limit": 80,
    },
    "agpr_model": {
        "supported": False,
        "verified_by": "hipcc -S --offload-arch=gfx936: v_mmac_f32_16x16x16_f16 v[1:4], v[5:6], v[7:8], v[1:4]",
        "v_mmac_accum_class": "VGPR",
        "implication": (
            "No separate AGPR file on gfx936; FP32 matrix accumulators consume VGPR directly. "
            "Widening M/N output tiles quickly pushes VGPR past 128 (4 waves/CU) or 256 (scratch spill)."
        ),
    },
    "dispatch_floor_us": 4.0,
}


def estimate_sgpr_max_waves_per_cu(sgpr_count: int) -> int:
    """Estimate theoretical max waves/CU limited by SGPR usage on gfx936."""
    if sgpr_count <= 0:
        return int(GFX936_MICROARCH["max_waves_per_cu"])
    granule = int(GFX936_MICROARCH["sgpr_file"]["granule"])
    alloc_sgpr = int(math.ceil(sgpr_count / granule) * granule)
    sgprs_per_simd = int(GFX936_MICROARCH["sgpr_file"]["sgprs_per_simd"])
    waves_per_simd = min(int(GFX936_MICROARCH["max_waves_per_simd"]), sgprs_per_simd // max(1, alloc_sgpr))
    return max(0, waves_per_simd * int(GFX936_MICROARCH["simds_per_cu"]))


def get_compact_microarch_card() -> dict[str, Any]:
    """Return a concise, high-signal microarchitecture card for LLM consumption."""
    return {
        "arch": GFX936_MICROARCH["arch"],
        "cu_and_wave": {
            "compute_units": 80,
            "simds_per_cu": 4,
            "wavefront_size": 64,
            "max_waves_per_cu": 40,
            "max_threads_per_block": 1024,
        },
        "lds": {
            "bytes_per_block_and_cu": 65536,
            "banks": 32,
            "cache_line_bytes": 64,
        },
        "registers": {
            "vgpr_max": 256,
            "vgpr_ladder_waves_per_cu": "<=24:40w, <=32:32w, <=64:16w, <=128:8w, <=256:4w",
            "sgpr_max_per_wave": 104,
            "sgpr_safe_no_limit": 80,
            "agpr_supported": False,
            "agpr_note": GFX936_MICROARCH["agpr_model"]["implication"],
        },
        "device_dispatch_floor_us": 4.0,
    }
