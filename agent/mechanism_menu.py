"""Small, deterministic mechanism menu for offline candidate admission.

The menu is deliberately controller-owned.  A model may select an existing
``candidate_id`` or ``mechanism_id``; it cannot provide launch parameters or
performance claims.  Binding stops at an offline stub and therefore never
authorizes compilation or device execution.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from agent.hardware_evidence import snapshot_digest, validate_snapshot


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2"
SCHEMA_VERSION = "mechanism-menu-v1"
SUPPORTED_TASKS = {"matmul_v1", "layernorm_compat_v1", "reduce_sum_v1"}


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()


def _file_evidence(relative: str) -> dict[str, Any]:
    path = EVIDENCE_ROOT / relative
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
        "available": path.is_file(),
    }


# The shape registry is intentionally small and exact.  Other shapes are
# rejected instead of silently inheriting a nearby schedule.
_SHAPES: dict[str, dict[str, list[int]]] = {
    "layernorm_compat_v1": {"L02": [2048, 4096], "L03": [4096, 1024]},
    "matmul_v1": {"L02": [1024, 1024, 1024], "L01": [512, 512, 512]},
    "reduce_sum_v1": {"L01": [512, 4096], "M03": [1024, 256]},
}


# Each record is a mechanism family, not a model-provided parameter object.
# ``parameter_ranges`` are checked again when a candidate is bound.
_MECHANISMS: dict[str, list[dict[str, Any]]] = {
    "layernorm_compat_v1": [
        {
            "mechanism_id": "ln.vectorized_load",
            "status": "allowed",
            "shape_conditions": {"shape_ids": ["L02", "L03"], "axis": 1},
            "parameter_ranges": {"vector_width": [2, 8], "threads": [64, 128], "elements_per_thread": [16, 128]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "layernorm.templates.vectorized_load",
            "known_failure_conditions": ["vector width does not divide the row tail", "register pressure spills"],
            "evidence": _file_evidence("adaptive-04/adaptive04-summary.json"),
        },
        {
            "mechanism_id": "ln.reduction_mapping",
            "status": "allowed",
            "shape_conditions": {"shape_ids": ["L02", "L03"], "axis": 1},
            "parameter_ranges": {"segments": [1, 4], "threads": [64, 256], "elements_per_thread": [8, 128]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "layernorm.templates.reduction_mapping",
            "known_failure_conditions": ["partial row coverage", "non-FP32 mean/variance accumulation"],
            "evidence": _file_evidence("adaptive-04/adaptive04-summary.json"),
        },
        {
            "mechanism_id": "ln.row_cache",
            "status": "allowed_history",
            "shape_conditions": {"shape_ids": ["L02", "L03"], "axis": 1},
            "parameter_ranges": {"tile": [1024, 4096], "threads": [64, 128], "elements_per_thread": [16, 128]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "layernorm.templates.row_cache",
            "known_failure_conditions": ["tile smaller than the full row", "temporary allocation dominates"],
            "evidence": _file_evidence("adaptive-03/adaptive-03-summary.json"),
        },
    ],
    "matmul_v1": [
        {
            "mechanism_id": "mm.mma",
            "status": "allowed",
            "shape_conditions": {"shape_ids": ["L01", "L02"], "axis": None},
            "parameter_ranges": {"block_m": [32, 128], "block_n": [32, 128], "block_k": [16, 32], "waves": [1, 4]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "matmul.templates.mma",
            "known_failure_conditions": ["unsupported MMA lowering", "tile does not cover M/N/K tails"],
            "evidence": _file_evidence("adaptive-03/adaptive-03-summary.json"),
        },
        {
            "mechanism_id": "mm.lds_reuse",
            "status": "allowed",
            "shape_conditions": {"shape_ids": ["L01", "L02"], "axis": None},
            "parameter_ranges": {"block_m": [32, 128], "block_n": [32, 128], "block_k": [16, 64], "stages": [1, 3]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "matmul.templates.lds_reuse",
            "known_failure_conditions": ["dynamic LDS exceeds 65536 bytes", "insufficient K coverage"],
            "evidence": _file_evidence("adaptive-04/adaptive04-summary.json"),
        },
        {
            "mechanism_id": "mm.pipeline",
            "status": "unverified",
            "shape_conditions": {"shape_ids": ["L01", "L02"], "axis": None},
            "parameter_ranges": {"block_m": [32, 128], "block_n": [32, 128], "block_k": [16, 32], "stages": [2, 3]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "matmul.templates.pipeline",
            "known_failure_conditions": ["stage count increases register pressure", "tail guard omitted"],
            "evidence": _file_evidence("adaptive-03/adaptive-03-summary.json"),
        },
    ],
    "reduce_sum_v1": [
        {
            "mechanism_id": "rs.row_parallel",
            "status": "unverified",
            "shape_conditions": {"shape_ids": ["L01", "M03"], "axis": 1},
            "parameter_ranges": {"rows_per_block": [1, 4], "columns_per_thread": [1, 8], "threads": [64, 256]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "reduce_sum.templates.row_parallel",
            "known_failure_conditions": ["row is not covered exactly once", "tail columns dropped"],
            "evidence": _file_evidence("adaptive-03/adaptive-03-summary.json"),
        },
        {
            "mechanism_id": "rs.partial_sum",
            "status": "unverified",
            "shape_conditions": {"shape_ids": ["L01", "M03"], "axis": 1},
            "parameter_ranges": {"rows_per_block": [1, 4], "columns_per_thread": [1, 8], "threads": [64, 256]},
            "hardware_preconditions": {"family": "BW1000", "arch": "gfx936", "wave_size": 64, "max_lds_bytes": 65536},
            "template_entry": "reduce_sum.templates.partial_sum",
            "known_failure_conditions": ["missing second-stage merge", "atomic or synchronization overhead"],
            "evidence": _file_evidence("adaptive-03/adaptive-03-summary.json"),
        },
    ],
}


# A few representative, controller-owned combinations.  They are deliberately
# not a Cartesian product and contain no model-supplied hardware numbers.
_PARAMETERS: dict[str, dict[str, list[dict[str, int]]]] = {
    "layernorm_compat_v1": {
        "L02": {
            "ln.vectorized_load": [{"vector_width": 4, "threads": 64, "elements_per_thread": 64}],
            "ln.reduction_mapping": [{"segments": 2, "threads": 128, "elements_per_thread": 32}],
            "ln.row_cache": [{"tile": 4096, "threads": 64, "elements_per_thread": 64}],
        },
        "L03": {
            "ln.vectorized_load": [{"vector_width": 4, "threads": 64, "elements_per_thread": 16}],
            "ln.reduction_mapping": [{"segments": 2, "threads": 128, "elements_per_thread": 8}],
            "ln.row_cache": [{"tile": 1024, "threads": 64, "elements_per_thread": 16}],
        },
    },
    "matmul_v1": {
        "L02": {
            "mm.mma": [{"block_m": 64, "block_n": 64, "block_k": 16, "waves": 2}],
            "mm.lds_reuse": [{"block_m": 64, "block_n": 64, "block_k": 32, "stages": 2}],
            "mm.pipeline": [{"block_m": 64, "block_n": 64, "block_k": 16, "stages": 2}],
        },
        "L01": {
            "mm.mma": [{"block_m": 32, "block_n": 64, "block_k": 16, "waves": 2}],
            "mm.lds_reuse": [{"block_m": 64, "block_n": 64, "block_k": 32, "stages": 2}],
            "mm.pipeline": [{"block_m": 64, "block_n": 64, "block_k": 16, "stages": 2}],
        },
    },
    "reduce_sum_v1": {
        "L01": {
            "rs.row_parallel": [{"rows_per_block": 1, "columns_per_thread": 4, "threads": 128}],
            "rs.partial_sum": [{"rows_per_block": 2, "columns_per_thread": 4, "threads": 128}],
        },
        "M03": {
            "rs.row_parallel": [{"rows_per_block": 1, "columns_per_thread": 2, "threads": 64}],
            "rs.partial_sum": [{"rows_per_block": 2, "columns_per_thread": 2, "threads": 64}],
        },
    },
}


def _mechanism(task: str, mechanism_id: str) -> dict[str, Any]:
    for record in _MECHANISMS.get(task, []):
        if record["mechanism_id"] == mechanism_id:
            return record
    raise ValueError(f"unknown mechanism: {mechanism_id}")


def _shape(task: str, shape_id: str, dims: list[int] | tuple[int, ...]) -> list[int]:
    expected = _SHAPES.get(task, {}).get(shape_id)
    if expected is None or list(dims) != expected:
        raise ValueError("shape does not match registered menu entry")
    return list(expected)


def _in_range(value: Any, bounds: list[int]) -> bool:
    return isinstance(value, int) and bounds[0] <= value <= bounds[1]


def _validate_parameters(record: dict[str, Any], parameters: dict[str, Any]) -> None:
    ranges = record["parameter_ranges"]
    if set(parameters) != set(ranges):
        raise ValueError("candidate parameters differ from registered mechanism menu")
    for name, bounds in ranges.items():
        if not _in_range(parameters[name], bounds):
            raise ValueError(f"candidate parameter out of range: {name}")


def _candidate(task: str, shape_id: str, dims: list[int], mechanism_id: str,
               parameters: dict[str, int]) -> dict[str, Any]:
    record = _mechanism(task, mechanism_id)
    if shape_id not in record["shape_conditions"]["shape_ids"]:
        raise ValueError("mechanism is not applicable to shape")
    _validate_parameters(record, parameters)
    key = {"task": task, "shape_id": shape_id, "dims": dims,
           "mechanism_id": mechanism_id, "parameters": parameters}
    candidate_id = "menu-" + _sha(key)[:24]
    schedule = {"mechanism": mechanism_id, "parameters": copy.deepcopy(parameters),
                "shape_guard": {"shape_id": shape_id, "dims": list(dims)}}
    return {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "task": task,
        "shape_id": shape_id,
        "dims": list(dims),
        "mechanism_id": mechanism_id,
        "parameters": copy.deepcopy(parameters),
        "execution_schedule": schedule,
        "shape_guard": {"shape_id": shape_id, "dims": list(dims)},
        "template_entry": record["template_entry"],
        "generation_source": "controller_generated",
        "evidence": copy.deepcopy(record["evidence"]),
    }


def menu_for(task: str, shape_id: str, dims: list[int] | tuple[int, ...]) -> dict[str, Any]:
    """Return a deterministic, machine-readable menu for one exact shape."""
    dims = _shape(task, shape_id, dims)
    mechanisms = [copy.deepcopy(item) for item in _MECHANISMS[task]
                  if shape_id in item["shape_conditions"]["shape_ids"]]
    candidates = []
    for mechanism in mechanisms:
        for params in _PARAMETERS[task][shape_id].get(mechanism["mechanism_id"], []):
            candidates.append(_candidate(task, shape_id, dims, mechanism["mechanism_id"], params))
    ids = [item["candidate_id"] for item in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("registered menu contains duplicate candidate IDs")
    return {"schema_version": SCHEMA_VERSION, "task": task, "shape_id": shape_id,
            "dims": dims, "mechanisms": mechanisms, "candidates": candidates,
            "model_selection_fields": ["candidate_id", "mechanism_id"],
            "model_selection_allowed": task != "reduce_sum_v1",
            "selection_policy": "g0_only_no_feedback" if task == "reduce_sum_v1" else "registered_mechanisms",
            "compile_allowed": False, "device_runs": 0}


def parse_model_selection(selection: dict[str, Any]) -> dict[str, str]:
    """Accept only an ID; arbitrary numeric/resource fields are rejected."""
    if not isinstance(selection, dict) or len(selection) != 1:
        raise ValueError("model selection must contain exactly one ID field")
    key, value = next(iter(selection.items()))
    if key not in {"candidate_id", "mechanism_id"} or not isinstance(value, str) or not value:
        raise ValueError("model may select only candidate_id or mechanism_id")
    return {key: value}


def selection_schema() -> dict[str, Any]:
    """Wire-level schema: the model can name an ID, never invent parameters."""
    return {
        "type": "object",
        "oneOf": [
            {"type": "object", "properties": {"candidate_id": {"type": "string", "minLength": 1}},
             "required": ["candidate_id"], "additionalProperties": False},
            {"type": "object", "properties": {"mechanism_id": {"type": "string", "minLength": 1}},
             "required": ["mechanism_id"], "additionalProperties": False},
        ],
    }


def _find_candidate(menu: dict[str, Any], selection: dict[str, str]) -> dict[str, Any]:
    selection = parse_model_selection(selection)
    if "candidate_id" in selection:
        for candidate in menu["candidates"]:
            if candidate["candidate_id"] == selection["candidate_id"]:
                return copy.deepcopy(candidate)
        raise ValueError("unknown candidate_id")
    matches = [candidate for candidate in menu["candidates"]
               if candidate["mechanism_id"] == selection["mechanism_id"]]
    if not matches:
        raise ValueError("unknown or shape-inapplicable mechanism_id")
    return copy.deepcopy(sorted(matches, key=lambda item: item["candidate_id"])[0])


def validate_menu_candidate(candidate: dict[str, Any], *, menu: dict[str, Any],
                            hardware_snapshot: dict[str, Any],
                            parent_source_hash: str) -> dict[str, Any]:
    """Validate a concrete menu record before the offline binding stub."""
    if candidate.get("candidate_id") not in {item["candidate_id"] for item in menu["candidates"]}:
        raise ValueError("candidate is not registered for this menu")
    if candidate.get("task") != menu["task"] or candidate.get("shape_id") != menu["shape_id"]:
        raise ValueError("candidate shape or task mismatch")
    if list(candidate.get("dims", [])) != menu["dims"]:
        raise ValueError("candidate dimensions mismatch")
    record = _mechanism(menu["task"], candidate.get("mechanism_id", ""))
    if record["status"] == "unverified":
        raise ValueError("unverified mechanism is not selectable")
    _validate_parameters(record, candidate.get("parameters", {}))
    registered = menu_for(menu["task"], menu["shape_id"], menu["dims"])
    canonical = next((c for c in registered["candidates"]
                      if c["candidate_id"] == candidate.get("candidate_id")), None)
    if canonical is None or candidate != canonical:
        raise ValueError("candidate differs from canonical registered record")
    if candidate.get("shape_guard") != {"shape_id": menu["shape_id"], "dims": menu["dims"]}:
        raise ValueError("candidate shape guard mismatch")
    validate_snapshot(hardware_snapshot, expected_pci=hardware_snapshot["device"]["pci"])
    if hardware_snapshot["workload"].get("shape") != menu["shape_id"] \
            or list(hardware_snapshot["workload"].get("dims", [])) != menu["dims"]:
        raise ValueError("hardware evidence shape mismatch")
    if hardware_snapshot["platform"].get("family") != record["hardware_preconditions"]["family"]:
        raise ValueError("wrong hardware family for mechanism")
    if hardware_snapshot["platform"].get("arch") != record["hardware_preconditions"]["arch"]:
        raise ValueError("wrong hardware architecture for mechanism")
    if hardware_snapshot["device"].get("arch") != hardware_snapshot["platform"]["arch"]:
        raise ValueError("device/platform architecture mismatch")
    launch = hardware_snapshot["launch"]
    for field in ("grid", "block", "tile"):
        if not 1 <= len(launch[field]) <= 3 or any(type(v) is not int or v <= 0 for v in launch[field]):
            raise ValueError(f"invalid {field} geometry")
    if not 64 <= math.prod(launch["block"]) <= 256 or math.prod(launch["block"]) % 64:
        raise ValueError("block threads violate Wave64 menu constraints")
    if launch["dynamic_lds_bytes"] > record["hardware_preconditions"]["max_lds_bytes"]:
        raise ValueError("dynamic LDS exceeds menu limit")
    if not isinstance(parent_source_hash, str) or len(parent_source_hash) != 64 \
            or any(char not in "0123456789abcdef" for char in parent_source_hash):
        raise ValueError("parent_source_hash must be a lowercase SHA-256")
    return copy.deepcopy(candidate)


def bind_menu_candidate(*, task: str, shape_id: str, dims: list[int], selection: dict[str, Any],
                        hardware_snapshot: dict[str, Any], parent_id: str,
                        parent_source_hash: str, semantic_contract: dict[str, Any],
                        parent_schedule: dict[str, Any], controller_revision: str,
                        used_candidate_ids: set[str] | None = None) -> dict[str, Any]:
    """Bind a controller candidate without opening compile or device paths."""
    menu = menu_for(task, shape_id, dims)
    if not menu["model_selection_allowed"]:
        raise ValueError("model selection disabled: no registered feedback response")
    candidate = _find_candidate(menu, selection)
    used = used_candidate_ids or set()
    if candidate["candidate_id"] in used:
        raise ValueError("duplicate candidate selection")
    validate_menu_candidate(candidate, menu=menu, hardware_snapshot=hardware_snapshot,
                            parent_source_hash=parent_source_hash)
    if not isinstance(semantic_contract, dict) or not semantic_contract:
        raise ValueError("semantic contract is required")
    if not isinstance(parent_schedule, dict) or not parent_schedule:
        raise ValueError("parent execution schedule is required")
    if semantic_contract.get("task") != task:
        raise ValueError("semantic task mismatch")
    if semantic_contract.get("shape_spec", {}).get("dims") != list(dims):
        raise ValueError("semantic shape mismatch")
    workload = hardware_snapshot["workload"]
    if semantic_contract.get("dtype") != workload["dtype"] or semantic_contract.get("layout") != workload["layout"]:
        raise ValueError("semantic dtype/layout conflicts with hardware workload")
    if parent_schedule == candidate["execution_schedule"]:
        raise ValueError("duplicate parent execution schedule")
    if not parent_id or not controller_revision:
        raise ValueError("parent identity is incomplete")
    proposal_hash = _sha({"selection": parse_model_selection(selection),
                          "candidate_id": candidate["candidate_id"]})
    lineage = {
        "operator": task, "shape": shape_id,
        "dtype": semantic_contract.get("dtype"), "layout": semantic_contract.get("layout"),
        "parent_id": parent_id, "parent_source_hash": parent_source_hash,
        "source_hash": None, "proposal_hash": proposal_hash,
        "device_pci": hardware_snapshot["device"]["pci"],
        "image_digest": hardware_snapshot["device"]["image_digest"],
        "controller_revision": controller_revision,
    }
    return {
        "status": "bound_offline",
        "source_materialized": False,
        "candidate_id": candidate["candidate_id"],
        "task": task,
        "shape_id": shape_id,
        "dims": list(dims),
        "generation_source": "controller_generated",
        "selection_source": "model_selected",
        "model_selection": parse_model_selection(selection),
        "parent_id": parent_id,
        "parent_source_hash": parent_source_hash,
        "semantic_contract": copy.deepcopy(semantic_contract),
        "semantic_contract_fingerprint": _sha(semantic_contract),
        "execution_schedule": copy.deepcopy(candidate["execution_schedule"]),
        "execution_schedule_fingerprint": _sha(candidate["execution_schedule"]),
        "parent_execution_schedule": copy.deepcopy(parent_schedule),
        "parent_execution_schedule_fingerprint": _sha(parent_schedule),
        "hardware_evidence": copy.deepcopy(hardware_snapshot),
        "hardware_snapshot_digest": snapshot_digest(hardware_snapshot),
        "lineage": lineage,
        "compile_allowed": False,
        "device_runs": 0,
        "performance_allowed": False,
    }


def catalog() -> dict[str, Any]:
    """Return all registered menu records for evidence generation."""
    return {task: {shape: menu_for(task, shape, dims)
                   for shape, dims in shapes.items()}
            for task, shapes in _SHAPES.items()}


__all__ = ["SCHEMA_VERSION", "SUPPORTED_TASKS", "menu_for", "catalog",
           "selection_schema", "parse_model_selection", "validate_menu_candidate",
           "bind_menu_candidate"]
