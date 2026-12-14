"""BW1000 resource predictions used to constrain shape-specific proposals.

The values produced here are predictions from registered hardware limits.  A
Profile or device package must be used before a prediction is described as an
observation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _positive(value: Any, default: int) -> int:
    return int(value) if type(value) in (int, float) and value > 0 else default


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _values(shape: Mapping[str, Any]) -> tuple[int, ...]:
    raw = shape.get("values")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(int(value) for value in raw)
    return tuple(int(shape[key]) for key in ("M", "N", "K") if key in shape)


def _limits(snapshot: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot = snapshot or {}
    identity = dict(snapshot.get("identity", {})) if isinstance(snapshot.get("identity"), Mapping) else {}
    limits = dict(snapshot.get("limits", {})) if isinstance(snapshot.get("limits"), Mapping) else {}
    return identity, limits


def matmul_resource_candidates(shape: Mapping[str, Any], snapshot: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Enumerate legal BW1000 tile candidates for one MatMul shape."""
    values = _values(shape)
    if len(values) != 3:
        raise ValueError("MatMul resource modeling requires M, N and K")
    m, n, k = values
    identity, limits = _limits(snapshot)
    wave = _positive(identity.get("wavefront_size"), 64)
    cu = _positive(identity.get("compute_units"), 80)
    lds_limit = _positive(limits.get("lds_bytes_per_block"), 65536)
    dtype_bytes = 2 if str(shape.get("dtype", "float16")).lower() in {"float16", "fp16", "bf16", "bfloat16"} else 4
    candidates = []
    for bm, bn, bk, threads, mechanism in (
        (32, 32, 16, 64, "low_launch"),
        (64, 64, 32, 128, "mmac64"),
        (128, 128, 32, 256, "mmac128"),
        (128, 256, 32, 256, "mmac_wide"),
    ):
        lds = 2 * (bm * bk + bk * bn) * dtype_bytes
        blocks = _ceildiv(m, bm) * _ceildiv(n, bn)
        padded_m = _ceildiv(m, bm) * bm
        padded_n = _ceildiv(n, bn) * bn
        padded_k = _ceildiv(k, bk) * bk
        useful_flops = 2 * m * n * k
        padded_flops = 2 * padded_m * padded_n * padded_k
        waste_ratio = padded_flops / useful_flops if useful_flops else 1.0
        candidates.append({
            "BM": bm, "BN": bn, "BK": bk, "threads": threads,
            "waves_per_block": _ceildiv(threads, wave), "grid_blocks": blocks,
            "lds_bytes": lds, "lds_fits": lds <= lds_limit,
            "blocks_per_cu": round(blocks / cu, 4), "mechanism": mechanism,
            "tail": {"M": m % bm, "N": n % bn, "K": k % bk},
            "padded_shape": {"M": padded_m, "N": padded_n, "K": padded_k},
            "padded_flops_over_useful": round(waste_ratio, 6),
            "tail_waste_class": ("none" if waste_ratio == 1.0 else
                                  "high" if waste_ratio >= 1.25 else "moderate"),
            "source": "prediction",
        })
    return candidates


def matmul_shape_family(shape: Mapping[str, Any]) -> str:
    """Classify GEMM geometry before choosing a tile.

    This is a dispatch hint derived from registered geometry.  It does not
    claim that a route is faster until the complete-call pair is measured.
    """
    values = _values(shape)
    if len(values) != 3:
        raise ValueError("MatMul shape family requires M, N and K")
    m, n, k = values
    if max(values) <= 128:
        return "small"
    if any(value % 16 for value in values):
        return "irregular_tail"
    if n >= 4 * max(1, m) and n >= 1024:
        return "wide"
    if m >= 4 * max(1, n) and m >= 1024:
        return "tall"
    if max(m, n) <= 2 * min(m, n):
        return "square"
    return "rectangular"


def matmul_dispatch_plan(shape: Mapping[str, Any], snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a shape-aware route and legal resource candidates.

    The returned route is a prediction used by the Agent prompt.  The
    evaluator must still compile, check the device package and pair wall time
    before accepting it.
    """
    family = matmul_shape_family(shape)
    candidates = matmul_resource_candidates(shape, snapshot)
    if family == "small":
        preferred = [candidates[0]]
        fallback = "parent_or_library_small"
        reason = "limit fragment and launch overhead for small GEMM"
    elif family == "irregular_tail":
        # Tail shapes need an explicit residual path.  Rank the legal main
        # tiles by padding waste before asking the Agent to measure them.
        preferred = sorted((c for c in candidates if c["lds_fits"]),
                           key=lambda c: (c["padded_flops_over_useful"], c["lds_bytes"]))[:2]
        fallback = "parent_tail_safe"
        reason = "split full tiles from residual M/N/K tiles when padding waste is material"
    elif family == "wide":
        preferred = [candidates[1], candidates[3], candidates[2]]
        fallback = "mmac64_wide_safe"
        reason = "increase B-column reuse while keeping row work bounded"
    elif family == "tall":
        preferred = [candidates[1], candidates[2]]
        fallback = "mmac64_tall_safe"
        reason = "increase A-row reuse without over-expanding the column tile"
    elif family == "square":
        preferred = [candidates[2], candidates[1]]
        fallback = "mmac64_square_safe"
        reason = "use larger square tiles when grid has enough blocks"
    else:
        preferred = [candidates[1], candidates[2]]
        fallback = "mmac64_rectangular_safe"
        reason = "balance row and column reuse for rectangular GEMM"
    preferred = [row for row in preferred if row["lds_fits"]]
    if not preferred:
        preferred = [row for row in candidates if row["lds_fits"]][:1]
    return {
        "family": family,
        "preferred_candidates": preferred,
        "fallback": fallback,
        "reason": reason,
        "tail_strategy": ("split_main_and_residual_tiles" if family == "irregular_tail"
                           else "masked_full_tiles"),
        "predicate": {"shape_id": shape.get("shape_id"), "family": family},
        "source": "prediction",
        "unknown_fields": ["occupancy", "dram_bytes", "dynamic_mmac", "vgpr_active"],
    }


def row_resource_candidates(shape: Mapping[str, Any], snapshot: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    values = _values(shape)
    if len(values) != 2:
        raise ValueError("row resource modeling requires M and N")
    rows, width = values
    identity, limits = _limits(snapshot)
    wave = _positive(identity.get("wavefront_size"), 64)
    cu = _positive(identity.get("compute_units"), 80)
    max_threads = _positive(limits.get("max_threads_per_block"), 1024)
    candidates = []
    for threads, rows_per_block, vector_width in ((64, 1, 1), (128, 1, 2), (256, 2, 2),
                                                  (512, 4, 2), (256, 1, 2)):
        if threads > max_threads:
            continue
        blocks = _ceildiv(rows, rows_per_block)
        padded_rows = _ceildiv(rows, rows_per_block) * rows_per_block
        padded_width = _ceildiv(width, vector_width) * vector_width
        useful = rows * width
        padded = padded_rows * padded_width
        waste_ratio = padded / useful if useful else 1.0
        candidates.append({
            "threads": threads, "waves_per_block": _ceildiv(threads, wave),
            "lanes_per_row": threads // rows_per_block,
            "max_columns_per_lane": _ceildiv(width, threads // rows_per_block),
            "rows_per_block": rows_per_block, "vector_width": vector_width,
            "grid_blocks": blocks, "blocks_per_cu": round(blocks / cu, 4),
            "tail": {"rows": rows % rows_per_block, "width": width % vector_width},
            "padded_shape": {"rows": padded_rows, "width": padded_width},
            "padded_elements_over_useful": round(waste_ratio, 6),
            "tail_waste_class": ("none" if waste_ratio == 1.0 else
                                  "high" if waste_ratio >= 1.25 else "moderate"),
            "source": "prediction",
        })
    return candidates


def row_shape_family(shape: Mapping[str, Any]) -> str:
    """Classify two-dimensional row operators before choosing a mapping."""
    values = _values(shape)
    if len(values) != 2:
        raise ValueError("row shape family requires rows and width")
    rows, width = values
    if rows <= 16 and width <= 256:
        return "small_decode"
    if width % 8 or rows % 4:
        return "irregular_tail"
    if width >= 4 * max(1, rows) or width >= 2048:
        return "wide_rows"
    if rows >= 4 * max(1, width) or (rows >= 2048 and width <= 512):
        return "tall_batch"
    return "balanced_rows"


def row_dispatch_plan(shape: Mapping[str, Any], snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a predictive row-operator dispatch plan for the Agent."""
    family = row_shape_family(shape)
    candidates = row_resource_candidates(shape, snapshot)
    by_mapping = {(c["threads"], c["rows_per_block"]): c for c in candidates}
    def rank(*keys):
        return [by_mapping[key] for key in keys if key in by_mapping] or candidates[:1]

    if family == "small_decode":
        preferred = rank((64, 1), (128, 1))
        fallback = "parent_or_library_small"
        reason = "limit launch and row-group overhead for decode-sized work"
    elif family == "irregular_tail":
        preferred = sorted(candidates, key=lambda c: (c["padded_elements_over_useful"], c["threads"]))[:2]
        fallback = "parent_tail_safe"
        reason = "keep a scalar or masked residual path for row and vector tails"
    elif family == "wide_rows":
        preferred = rank((256, 1), (128, 1), (256, 2))
        fallback = "parent_wide_row_safe"
        reason = "give each wave enough contiguous columns while limiting row staging"
    elif family == "tall_batch":
        preferred = rank((256, 2), (512, 4), (128, 1))
        fallback = "parent_tall_row_safe"
        reason = "group rows only when launch parallelism amortizes reduction setup"
    else:
        preferred = rank((128, 1), (256, 2), (64, 1))
        fallback = "parent_balanced_row_safe"
        reason = "balance row ownership, vector width and wave occupancy"
    return {
        "family": family,
        "preferred_candidates": preferred,
        "fallback": fallback,
        "reason": reason,
        "tail_strategy": "split_main_and_residual_rows" if family == "irregular_tail" else "masked_vector_tail",
        "predicate": {"shape_id": shape.get("shape_id"), "family": family},
        "source": "prediction",
        "unknown_fields": ["occupancy", "dram_bytes", "active_registers"],
    }


def resource_summary(shape: Mapping[str, Any], snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    family = str(shape.get("family", ""))
    if family in {"matmul", "matmul-bias-silu"} or len(_values(shape)) == 3:
        candidates = matmul_resource_candidates(shape, snapshot)
    else:
        candidates = row_resource_candidates(shape, snapshot)
    return {
        "shape_id": shape.get("shape_id"),
        "family": family,
        "candidates": candidates,
        "selection_rule": "filter lds_fits, then compare same-PCI complete-call wall",
        "measured_fields": [],
        "unknown_fields": ["occupancy", "dram_bytes", "dynamic_mmac", "vgpr_active"],
        "prediction_source": "registered hardware limits and geometry",
    }
