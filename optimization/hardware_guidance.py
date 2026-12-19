"""Shape-specific hardware guidance for BW1000 source campaigns.

The source campaign already freezes a device snapshot.  This module derives
small, reviewable planning facts from that snapshot and a registered shape.
Derived values are predictions unless they come from a bound Profile or
device package.  The module deliberately keeps the prediction/measured
boundary explicit so a model cannot turn a tile estimate into a performance
claim.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from optimization.resource_model import (matmul_dispatch_plan, matmul_resource_candidates,
                                         row_dispatch_plan, row_resource_candidates)


GUIDANCE_VERSION = "hcu-hardware-guidance-v1"

_FAMILY_BY_TASK = {
    "add_relu_fp16_v1": "elementwise",
    "add_relu_fp32_v1": "elementwise",
    "op01_f32_weekly_v2": "elementwise",
    "silu_fp16_dev_v1": "elementwise",
    "swiglu_fp16_v1": "swiglu",
    "reduce_sum_v1": "reduce-sum",
    "op02_f32_weekly_v2": "reduce-sum",
    "softmax_v1": "softmax",
    "rmsnorm_v1": "rmsnorm",
    "qwen2_post_attention_rmsnorm_bf16": "qwen2-rmsnorm-bf16",
    "layernorm_compat_v1": "layernorm",
    "matmul_v1": "matmul",
    "residual_rmsnorm_v1": "residual-rmsnorm",
    "matmul_bias_silu_v1": "matmul-bias-silu",
}

_DTYPE_BYTES = {
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float32": 4,
    "fp32": 4,
}

_MECHANISM_MENU = {
    "elementwise": ["memory_supply", "parallelism", "launch_overhead", "tail_handling"],
    "swiglu": ["fusion", "memory_supply", "parallelism", "launch_overhead", "tail_handling"],
    "reduce-sum": ["parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "softmax": ["parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "rmsnorm": ["parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "qwen2-rmsnorm-bf16": ["parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "layernorm": ["parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "residual-rmsnorm": ["fusion", "parallelism", "reduction_structure", "memory_supply", "resource_pressure", "tail_handling"],
    "matmul": ["isa_path", "resource_pressure", "memory_supply", "parallelism", "tail_handling"],
    "matmul-bias-silu": ["isa_path", "fusion", "resource_pressure", "memory_supply", "parallelism",
                         "launch_overhead", "tail_handling"],
}


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _positive(value: Any, default: int) -> int:
    value = _number(value)
    return int(value) if value is not None and value > 0 else default


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _family(task_key: str) -> str:
    return _FAMILY_BY_TASK.get(task_key, "unknown")


def _shape_values(shape: Mapping[str, Any]) -> dict[str, int]:
    values: dict[str, int] = {}
    for key in ("M", "N", "K", "T", "I", "rows", "width", "length"):
        value = _number(shape.get(key))
        if value is not None and value > 0:
            values[key] = int(value)
    axes = shape.get("axes") or shape.get("dimensions")
    raw = shape.get("values")
    if isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)) and isinstance(raw, Sequence):
        for axis, value in zip(axes, raw):
            if isinstance(axis, str) and _number(value) is not None and value > 0:
                values.setdefault(axis, int(value))
    dims = shape.get("dims")
    if isinstance(dims, Sequence) and not isinstance(dims, (str, bytes)):
        names = ("M", "N", "K") if len(dims) == 3 else ("M", "N") if len(dims) == 2 else ("N",)
        for name, value in zip(names, dims):
            if _number(value) is not None and value > 0:
                values.setdefault(name, int(value))
    return values


def _dtype_bytes(shape: Mapping[str, Any]) -> int:
    dtype = str(shape.get("dtype") or shape.get("input_dtype") or "float16").lower()
    return _DTYPE_BYTES.get(dtype, 2)


def _memory(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    memory = snapshot.get("memory")
    if isinstance(memory, Mapping):
        return dict(memory)
    limits = snapshot.get("limits", {})
    return dict(limits) if isinstance(limits, Mapping) else {}


def _device(snapshot: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(snapshot, Mapping):
        return {}, {}, {}
    identity = snapshot.get("identity") if isinstance(snapshot.get("identity"), Mapping) else {}
    limits = snapshot.get("limits") if isinstance(snapshot.get("limits"), Mapping) else {}
    dynamic = snapshot.get("kernel_dynamic") if isinstance(snapshot.get("kernel_dynamic"), Mapping) else {}
    return dict(identity), dict(limits), dict(dynamic)


def _shape_class(blocks: int, compute_units: int, *, tail: bool = False) -> str:
    if tail:
        return "irregular_tail"
    if blocks < max(1, 2 * compute_units):
        return "small"
    if blocks < max(2, 8 * compute_units):
        return "medium"
    return "large"


def _resident_proxy(threads: int, lds_bytes: int, limits: Mapping[str, Any]) -> dict[str, Any]:
    max_threads = _positive(limits.get("max_threads_per_compute_unit"), 2560)
    lds_limit = _positive(limits.get("lds_bytes_per_compute_unit"), 65536)
    return {
        "blocks_from_threads": max(1, max_threads // max(1, threads)),
        "blocks_from_lds": max(1, lds_limit // max(1, lds_bytes)) if lds_bytes else None,
        "source": "prediction",
    }


def _matmul_guidance(family: str, values: Mapping[str, int], shape: Mapping[str, Any],
                     identity: Mapping[str, Any], limits: Mapping[str, Any], dynamic: Mapping[str, Any]) -> dict[str, Any]:
    m, n, k = (_positive(values.get(name), 1) for name in ("M", "N", "K"))
    dtype_bytes = _dtype_bytes(shape)
    wave = _positive(identity.get("wavefront_size"), 64)
    cu = _positive(identity.get("compute_units"), 1)
    resource_shape = {**shape, "values": [m, n, k], "dtype": shape.get("dtype", "float16")}
    candidates = matmul_resource_candidates(resource_shape, {"identity": identity, "limits": limits})
    dispatch = matmul_dispatch_plan(resource_shape, {"identity": identity, "limits": limits})
    bucket = shape.get("bucket")
    base_index = 0 if bucket == "small" else 2 if bucket == "large" else 1
    if shape.get("tail") or any(value % 16 for value in (m, n, k)):
        base_index = 0
    base = candidates[min(base_index, len(candidates) - 1)]
    for row in candidates:
        row["resource_source"] = row.pop("source", "prediction")
    logical_bytes = dtype_bytes * (m * k + k * n + m * n)
    flops = 2 * m * n * k
    ai = flops / logical_bytes if logical_bytes else None
    tail = (m % base["BM"] != 0 or n % base["BN"] != 0 or k % base["BK"] != 0)
    cls = bucket if bucket in {"small", "medium", "large"} else _shape_class(base["grid_blocks"], cu, tail=tail)
    if tail:
        cls = "irregular_tail"
    if cls == "small":
        bottleneck = "launch_overhead_or_insufficient_parallelism"
        preferred = ["parallelism", "launch_overhead", "isa_path", "tail_handling"]
        fallback = "same-card library or smallest verified tile"
    elif cls == "medium":
        bottleneck = "tile_reuse_and_resource_pressure"
        preferred = ["isa_path", "resource_pressure", "memory_supply", "parallelism", "tail_handling"]
        fallback = "64x64x32 MMAC route when larger tile exceeds resource budget"
    else:
        bottleneck = "matrix_instruction_supply_or_memory_reuse"
        preferred = ["isa_path", "memory_supply", "resource_pressure", "parallelism", "tail_handling"]
        fallback = "last confirmed tile and same-card library"
    if family == "matmul-bias-silu":
        preferred.insert(0, "launch_overhead")
    unknown = sorted(k for k, v in dynamic.items() if v is None)
    return {
        "shape_class": cls,
        "dimensions": {"M": m, "N": n, "K": k},
        "dtype_bytes": dtype_bytes,
        "arithmetic_intensity_flop_per_byte": round(ai, 6) if ai is not None else None,
        "logical_bytes": logical_bytes,
        "flops": flops,
        "tail": {"M": m % base["BM"], "N": n % base["BN"], "K": k % base["BK"]},
        "base_geometry": base,
        "tile_candidates": candidates,
        "dispatch_plan": dispatch,
        "tail_strategy": dispatch.get("tail_strategy", "masked_full_tiles"),
        "shape_bucket": bucket,
        "resident_proxy": _resident_proxy(base["threads"], base["lds_bytes"], limits),
        "bottleneck": {"kind": bottleneck, "source": "prediction", "unknown_dynamic": unknown},
        "preferred_mechanisms": preferred,
        "required_measurements": ["device_package", "sass_or_isa", "correctness", "same_pci_wall_pair", "a_a_noise"],
        "falsification": [
            "device graph is equivalent to the parent",
            "MMAC opcode is absent from the loaded gfx936 device object",
            "candidate regresses any targeted shape after A/A calibration",
            "tail witness or FP32 accumulation contract fails",
        ],
        "fallback": fallback,
    }


def _softmax_storage(width: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Model the registered power-of-two fragment layout, before compiler reuse."""
    by_lanes = []
    for lanes in sorted({c["lanes_per_row"] for c in candidates}):
        padded = max(lanes, 1 << (width - 1).bit_length())
        slots = _ceildiv(padded, lanes)
        by_lanes.append({
            "lanes_per_row": lanes, "padded_columns": padded, "slots_per_lane": slots,
            "one_fp32_fragment_bytes_per_lane": 4 * slots,
            "two_fp32_fragments_bytes_per_lane": 8 * slots,
        })
    return {
        "source": "prediction", "by_lanes": by_lanes,
        "scope": "balanced power-of-two row fragments, excluding reductions and temporaries",
        "check": "Fix lane mapping. Compare device code, VGPR and spills before crediting in-place exp reuse.",
    }


def _row_guidance(family: str, values: Mapping[str, int], shape: Mapping[str, Any],
                 identity: Mapping[str, Any], limits: Mapping[str, Any], dynamic: Mapping[str, Any]) -> dict[str, Any]:
    rows = _positive(values.get("M") or values.get("rows") or values.get("T"), 1)
    width = _positive(values.get("N") or values.get("width") or values.get("I") or values.get("length"), 1)
    wave = _positive(identity.get("wavefront_size"), 64)
    cu = _positive(identity.get("compute_units"), 1)
    resource_shape = {**shape, "values": [rows, width], "dtype": shape.get("dtype", "float16")}
    candidates = row_resource_candidates(resource_shape, {"identity": identity, "limits": limits})
    dispatch = row_dispatch_plan(resource_shape, {"identity": identity, "limits": limits})
    bucket = shape.get("bucket")
    selected = (dispatch["preferred_candidates"][0] if dispatch["preferred_candidates"] else None) or {
        "threads": 128, "waves_per_block": 2, "rows_per_block": 1, "vector_width": 1,
        "grid_blocks": rows, "blocks_per_cu": round(rows / cu, 4), "source": "prediction",
    }
    threads = selected["threads"]
    row_group = selected["rows_per_block"]
    blocks = _ceildiv(rows, row_group)
    lanes = threads // row_group
    tail = (rows % row_group != 0) or width % lanes != 0
    cls = _shape_class(blocks, cu, tail=tail)
    if family == "reduce-sum":
        bottleneck = "wave_reduction_or_memory_supply" if width >= 1024 else "launch_overhead_or_wave_occupancy"
    elif family in {"rmsnorm", "qwen2-rmsnorm-bf16", "layernorm", "residual-rmsnorm"}:
        bottleneck = "row_grouping_and_private_lifetime" if row_group > 1 else "row_reduction_and_reload"
    elif family == "softmax":
        bottleneck = "max_sum_reduction_and_exp_reuse"
    else:
        bottleneck = "memory_supply_and_vector_width"
    bytes_per_row = width * _dtype_bytes(shape)
    output_bytes = bytes_per_row if family == "softmax" else (4 if family == "reduce-sum" else 0)
    return {
        "shape_class": cls,
        "shape_family": dispatch["family"],
        "dimensions": {"rows": rows, "width": width},
        "threads": threads,
        "waves_per_block": _ceildiv(threads, wave),
        "resource_candidates": candidates,
        "dispatch_plan": dispatch,
        "selected_resource": selected,
        "shape_bucket": bucket,
        "rows_per_block_prediction": row_group,
        "grid_blocks": blocks,
        "blocks_per_cu": round(blocks / cu, 4),
        "logical_bytes_per_call": rows * (bytes_per_row + output_bytes),
        **({"exponential_storage": _softmax_storage(width, candidates)} if family == "softmax" else {}),
        "lanes_per_row": lanes,
        "tail": {"rows": rows % row_group, "width": width % lanes},
        "tail_strategy": dispatch["tail_strategy"],
        "bottleneck": {"kind": bottleneck, "source": "prediction",
                        "unknown_dynamic": sorted(k for k, v in dynamic.items() if v is None)},
        "preferred_mechanisms": list(_MECHANISM_MENU.get(family, ["memory_supply", "parallelism", "tail_handling"])),
        "required_measurements": ["device_package", "grid_block", "correctness", "same_pci_wall_pair", "a_a_noise"],
        "falsification": [
            "changed row ownership or lane coverage is absent from the device graph",
            "tail witness, cancellation or epsilon contract fails",
            "candidate regresses a targeted shape after A/A calibration",
            "private staging increases scratch or register pressure without wall gain",
        ],
        "fallback": "last confirmed row mapping or same-card library",
    }


def _elementwise_guidance(family: str, values: Mapping[str, int], shape: Mapping[str, Any],
                         identity: Mapping[str, Any], dynamic: Mapping[str, Any]) -> dict[str, Any]:
    n = _positive(values.get("N") or values.get("I") or values.get("length"), 1)
    dims = {"N": n}
    if family == "swiglu":
        dims = {"T": values.get("T", values.get("M")), "I": values.get("I", values.get("N"))}
        if not all(dims.values()):
            raise ValueError("SwiGLU requires T and I")
        n = dims["T"] * dims["I"]
    bucket = shape.get("bucket")
    threads = 64 if bucket == "small" else 256 if bucket == "large" else 128
    max_threads = _positive((identity.get("max_threads_per_block") or 1024), 1024)
    threads = min(threads, max_threads)
    vector_width = 4 if n % 4 == 0 else 2 if n % 2 == 0 else 1
    candidates = []
    for candidate_threads in (64, 128, 256, 512):
        if candidate_threads <= max_threads:
            for candidate_vector in (1, 2, 4):
                candidates.append({
                    "threads": candidate_threads, "vector_width": candidate_vector,
                    "grid_blocks": _ceildiv(n, candidate_threads * candidate_vector),
                    "source": "prediction",
                })
    blocks = _ceildiv(n, threads * vector_width)
    cu = _positive(identity.get("compute_units"), 1)
    tail = n % (threads * vector_width) != 0
    return {
        "shape_class": _shape_class(blocks, cu, tail=tail),
        "shape_bucket": bucket,
        "dimensions": dims, "elements": n,
        "threads": threads,
        "vector_width_prediction": vector_width,
        "resource_candidates": candidates,
        "grid_blocks": blocks,
        "blocks_per_cu": round(blocks / cu, 4),
        "tail": {"N": n % vector_width, "block_remainder": n % (threads * vector_width),
                 "unaligned_x4": n % 4},
        "bottleneck": {"kind": "memory_supply_or_launch_overhead", "source": "prediction",
                        "unknown_dynamic": sorted(k for k, v in dynamic.items() if v is None)},
        "preferred_mechanisms": list(_MECHANISM_MENU.get(family, ["memory_supply", "tail_handling"])),
        "required_measurements": ["device_package", "grid_block", "correctness", "same_pci_wall_pair", "a_a_noise"],
        "falsification": [
            "vector width does not appear in the loaded device graph",
            "tail witness or fusion/lifecycle contract fails",
            "candidate regresses a targeted shape after A/A calibration",
        ],
        "fallback": "scalar tail-safe parent path",
    }


def shape_guidance(snapshot: Mapping[str, Any] | None, task_key: str, shape: Mapping[str, Any],
                  *, parent_binding: Mapping[str, Any] | None = None,
                  profile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Derive a JSON-safe plan for one registered shape."""
    identity, limits, dynamic = _device(snapshot)
    family = _family(task_key)
    values = _shape_values(shape)
    if family in {"matmul", "matmul-bias-silu"}:
        details = _matmul_guidance(family, values, shape, identity, limits, dynamic)
    elif family in {"elementwise", "swiglu"}:
        details = _elementwise_guidance(family, values, shape, {**identity, **limits}, dynamic)
    else:
        details = _row_guidance(family, values, shape, identity, limits, dynamic)
    details["shape_id"] = shape.get("shape_id")
    details["task_family"] = family
    details["layout"] = shape.get("layout", "contiguous")
    details["stage"] = shape.get("stage", "development")
    details["parent_binding"] = dict(parent_binding) if isinstance(parent_binding, Mapping) else None
    details["profile_binding"] = dict(profile) if isinstance(profile, Mapping) else None
    details["all_derived_values_source"] = "prediction"
    return details


def build_hardware_plan(snapshot: Mapping[str, Any] | None, task_key: str,
                        shapes: Sequence[Mapping[str, Any]], *,
                        parent_bindings: Mapping[str, Mapping[str, Any]] | None = None,
                        profiles: Mapping[str, Mapping[str, Any]] | None = None,
                        target_speedup: float | None = None) -> dict[str, Any]:
    """Build the structured plan injected into every model round."""
    identity, limits, dynamic = _device(snapshot)
    parent_bindings = parent_bindings or {}
    profiles = profiles or {}
    policies = [shape_guidance(snapshot, task_key, shape,
                               parent_binding=parent_bindings.get(str(shape.get("shape_id"))),
                               profile=profiles.get(str(shape.get("shape_id")))) for shape in shapes]
    memory = _memory(snapshot or {})
    facts = {
        "identity": {key: identity.get(key) for key in ("product", "arch", "arch_family", "wavefront_size", "compute_units", "pci_bus_id")},
        "limits": {key: limits.get(key) for key in ("max_threads_per_block", "max_threads_per_compute_unit", "lds_bytes_per_block", "lds_bytes_per_compute_unit", "registers_per_block")},
        "memory": {key: memory.get(key) for key in ("memory_clock_khz", "memory_bus_width_bits", "theoretical_bandwidth_bytes_per_second") if key in memory},
        "dynamic_status": {key: ("measured" if value is not None else "unknown") for key, value in dynamic.items()},
        "source": "snapshot_static_plus_shape_prediction",
    }
    return {
        "version": GUIDANCE_VERSION,
        "resource_model_version": "bw1000-resource-model-v1",
        "phase": "diagnose",
        "task": task_key,
        "hardware_facts": facts,
        "shape_policy": policies,
        "mechanism_menu": list(_MECHANISM_MENU.get(_family(task_key), [])),
        "stage_rules": [
            "diagnose one bottleneck from current evidence",
            "prescribe one mechanism family and one parameter axis",
            "patch only that axis while preserving dtype, layout, precision and timing boundary",
            "audit loaded device graph, grid, block, LDS, VGPR/SGPR and ISA",
            "measure correctness then same-PCI A/A and paired complete-call windows",
        ],
        "required_output": [
            "bottleneck", "mechanism", "single_change", "shape_policy", "resource_prediction",
            "dispatch_predicate", "fallback", "expected_observation", "falsification", "stop_if",
        ],
        "stop_if": [
            "device graph is equivalent to the parent",
            "required hardware evidence is missing",
            "any targeted shape fails correctness or regresses after A/A calibration",
            "a prediction is presented as measured",
        ],
        "target_speedup": target_speedup,
        "target_definition": "candidate complete-call wall <= parent complete-call wall / target_speedup" if target_speedup else None,
    }


def target_speedup_policy(speedup_by_shape: Mapping[str, Any], target: float = 1.5) -> dict[str, Any]:
    """Apply a strict per-shape target without hiding infeasible shapes."""
    rows = {}
    for shape_id, value in speedup_by_shape.items():
        speedup = _number(value)
        rows[shape_id] = {
            "speedup": speedup,
            "target": target,
            "status": "qualified" if speedup is not None and speedup >= target else "infeasible",
            "reason": None if speedup is not None and speedup >= target else "measured speedup is below the per-shape target",
        }
    return {
        "target": target,
        "all_shapes_qualified": bool(rows) and all(row["status"] == "qualified" for row in rows.values()),
        "shapes": rows,
    }
