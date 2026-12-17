"""Contract-first controller for the adaptive-04 feedback preflight.

The module is deliberately independent of the device runner.  It consumes a
structured Proposal v2, checks the semantic contract before applying edits, and
keeps execution-plan changes separate from computation semantics.  Device
measurements are references only; predictions are never promoted to measured
facts here.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from collections import Counter
from typing import Any


PROPOSAL_FIELDS = (
    "action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
    "resource_prediction", "edits", "expected_schedule_delta",
    "proof_obligations",
)
ACTIONS = {"proposal", "repair", "noop"}
ROUTES = {"measurement", "repair_compile", "repair_numeric",
          "repair_performance", "exploration"}
MECHANISMS = {
    "matmul_v1": {"mma", "tile", "lds_reuse", "wave_mapping", "pipeline"},
    "layernorm_compat_v1": {"row_cache", "vectorized_load", "reduction_mapping"},
    "reduce_sum_v1": {"row_parallel", "partial_sum"},
}
FORBIDDEN = {
    "import_source", "T.FullRow", "T.thread_binding", "T.cast",
    "__import__", "exec", "eval",
}
SCHEDULE_KEYS = {
    "tile", "wave", "block", "grid", "vectorization", "lds", "LDS",
    "mma", "mfma", "pipeline", "stage", "stages", "register",
    "registers", "launch", "threads", "num_stages",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def semantic_contract(*, task: str, inputs: int, outputs: int,
                      shape_spec: dict[str, Any], dtype: Any, layout: Any,
                      reduction_axis: Any, math_ops: Any,
                      output_writeback: Any) -> dict[str, Any]:
    """Return the canonical semantic contract used for admission."""
    return {
        "task": task,
        "inputs": int(inputs),
        "outputs": int(outputs),
        "shape_spec": copy.deepcopy(shape_spec),
        "dtype": copy.deepcopy(dtype),
        "layout": copy.deepcopy(layout),
        "reduction_axis": copy.deepcopy(reduction_axis),
        "math_ops": sorted(set(_as_list(math_ops))),
        "output_writeback": copy.deepcopy(output_writeback),
    }


def execution_schedule(*, tile: Any = None, wave: Any = None,
                       block: Any = None, grid: Any = None,
                       vectorization: Any = None, lds: Any = None,
                       mma: Any = None, mfma: Any = None,
                       pipeline: Any = None, stage: Any = None,
                       registers: Any = None, launch: Any = None,
                       **extra: Any) -> dict[str, Any]:
    """Return a schedule-only record; unknown keys are retained for evidence."""
    result = {
        "tile": tile, "wave": wave, "block": block, "grid": grid,
        "vectorization": vectorization, "lds": lds, "mma": mma,
        "mfma": mfma, "pipeline": pipeline, "stage": stage,
        "registers": registers, "launch": launch,
    }
    result.update(extra)
    return result


def contracts_equal(parent: dict[str, Any], candidate: dict[str, Any]) -> bool:
    return fingerprint(parent) == fingerprint(candidate)


def contract_bundle(semantic: dict[str, Any], schedule: dict[str, Any]) -> dict[str, Any]:
    return {
        "semantic_contract": copy.deepcopy(semantic),
        "execution_schedule": copy.deepcopy(schedule),
        "semantic_contract_fingerprint": fingerprint(semantic),
        "execution_schedule_fingerprint": fingerprint(schedule),
    }


def schema() -> dict[str, Any]:
    string = {"type": "string", "minLength": 1}
    prediction = {
        "type": "object",
        "properties": {
            "source": {"const": "prediction"},
            "waves": {"type": "array", "minItems": 2, "maxItems": 2},
            "threads": {"type": "array", "minItems": 2, "maxItems": 2},
            "LDS": {"type": "array", "minItems": 2, "maxItems": 2},
            "registers": {"type": "array", "minItems": 2, "maxItems": 2},
            "occupancy": {"type": "array", "minItems": 2, "maxItems": 2},
        },
        "required": ["source", "waves", "threads", "LDS", "registers", "occupancy"],
        "additionalProperties": False,
    }
    edit = {
        "type": "object",
        "properties": {
            "file": string, "unique_anchor": string, "old_hash": string,
            "new_text": {"type": "string"},
            "expected_match_count": {"type": "integer", "const": 1},
        },
        "required": ["file", "unique_anchor", "old_hash", "new_text",
                     "expected_match_count"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": sorted(ACTIONS)},
            "mechanism": string,
            "route": {"type": "string", "enum": sorted(ROUTES)},
            "shape_ids": {"type": "array", "items": string, "minItems": 1},
            "hardware_evidence_ids": {"type": "array", "items": string},
            "resource_prediction": prediction,
            "edits": {"type": "array", "maxItems": 2, "items": edit},
            "expected_schedule_delta": {"type": "object"},
            "proof_obligations": {"type": "array", "items": string},
        },
        "required": list(PROPOSAL_FIELDS),
        "additionalProperties": False,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_range(value: Any, name: str) -> None:
    _require(isinstance(value, list) and len(value) == 2,
             f"{name} prediction must be a two-value range")
    _require(all(isinstance(x, (int, float)) and x >= 0 for x in value),
             f"{name} prediction must be non-negative")
    _require(value[0] <= value[1], f"{name} prediction range is reversed")


def validate_proposal(proposal: dict[str, Any], *, task: str,
                      shape_ids: set[str] | list[str],
                      hardware_evidence_ids: set[str] | list[str],
                      parent_semantic: dict[str, Any],
                      candidate_semantic: dict[str, Any] | None = None,
                      parent_schedule: dict[str, Any] | None = None,
                      candidate_schedule: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate a Proposal v2 and return fingerprints used by the evidence ledger."""
    _require(isinstance(proposal, dict), "proposal must be an object")
    _require(set(proposal) == set(PROPOSAL_FIELDS), "Proposal v2 fields differ")
    _require(proposal["action"] in ACTIONS, "invalid Proposal v2 action")
    _require(task in MECHANISMS, f"unknown task: {task}")
    _require(proposal["mechanism"] in MECHANISMS[task],
             f"mechanism is not registered for {task}")
    _require(proposal["route"] in ROUTES, "invalid Proposal v2 route")
    _require(set(proposal["shape_ids"]).issubset(set(shape_ids)) and proposal["shape_ids"],
             "proposal shape_ids outside target")
    _require(set(proposal["hardware_evidence_ids"]).issubset(set(hardware_evidence_ids)),
             "proposal references unknown hardware evidence")
    pred = proposal["resource_prediction"]
    _require(isinstance(pred, dict) and pred.get("source") == "prediction",
             "resource_prediction must be marked as prediction")
    for key in ("waves", "threads", "LDS", "registers", "occupancy"):
        _check_range(pred.get(key), key)
    _require(isinstance(proposal["edits"], list) and len(proposal["edits"]) <= 2,
             "edits must contain at most two entries")
    seen = set()
    for edit in proposal["edits"]:
        _require(set(edit) == {"file", "unique_anchor", "old_hash", "new_text",
                               "expected_match_count"}, "invalid exact edit fields")
        _require(edit["expected_match_count"] == 1, "edit match count must be one")
        _require(edit["unique_anchor"] not in seen, "duplicate edit anchor")
        seen.add(edit["unique_anchor"])
        _require(len(edit["old_hash"]) == 64 and all(c in "0123456789abcdef" for c in edit["old_hash"]),
                 "old_hash must be a SHA-256")
        for bad in FORBIDDEN:
            _require(bad not in edit["new_text"], f"forbidden API or import: {bad}")
    for value in proposal["expected_schedule_delta"].keys():
        _require(value in SCHEDULE_KEYS, f"semantic field in schedule delta: {value}")
    _require(isinstance(proposal["proof_obligations"], list),
             "proof_obligations must be a list")
    if candidate_semantic is not None:
        _require(contracts_equal(parent_semantic, candidate_semantic),
                 "semantic_contract_changed")
    if parent_schedule is not None and candidate_schedule is not None:
        _require(isinstance(candidate_schedule, dict), "candidate execution schedule missing")
        _require(fingerprint(candidate_schedule) != fingerprint(parent_schedule)
                 or not proposal["edits"],
                 "execution schedule did not change for a non-noop proposal")
    return {
        "semantic_contract": copy.deepcopy(parent_semantic),
        "execution_schedule": copy.deepcopy(candidate_schedule or parent_schedule or {}),
        "semantic_contract_fingerprint": fingerprint(parent_semantic),
        "execution_schedule_fingerprint": fingerprint(candidate_schedule or parent_schedule or {}),
        "proposal_fingerprint": fingerprint(proposal),
    }


def apply_exact_edits(source: str, edits: list[dict[str, Any]]) -> str:
    """Apply only uniquely anchored, hash-checked edits; no source injection."""
    result = source
    for edit in edits:
        anchor = edit["unique_anchor"]
        _require(result.count(anchor) == edit["expected_match_count"],
                 "edit anchor match count differs")
        _require(hashlib.sha256(anchor.encode()).hexdigest() == edit["old_hash"],
                 "edit old_hash does not describe the anchored text")
        result = result.replace(anchor, edit["new_text"], 1)
    _require(result != source or not edits, "edits did not change source")
    return result


def has_shape_guard(source: str, dims: list[int] | tuple[int, ...]) -> bool:
    """Check for an explicit target-shape guard in a generated build."""
    return repr(tuple(dims)) in source


def stable_edit(source: str, *, anchor: str, replacement: str,
                file: str = "editable_kernel_body") -> dict[str, Any]:
    """Construct an exact edit only when its contextual anchor is unique."""
    if source.count(anchor) != 1:
        raise ValueError("anchor must uniquely match current parent body")
    return {
        "file": file,
        "unique_anchor": anchor,
        "old_hash": hashlib.sha256(anchor.encode()).hexdigest(),
        "new_text": replacement,
        "expected_match_count": 1,
    }


def extract_semantic_contract(source: str, *, task: str,
                              shape_spec: dict[str, Any], dtype: Any = "unknown",
                              layout: Any = "unknown", reduction_axis: Any = None,
                              output_writeback: Any = "unknown") -> dict[str, Any]:
    """Conservative AST summary; callers may provide a richer frozen contract."""
    tree = ast.parse(source)
    names = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
    calls = sorted({n.func.attr if isinstance(n.func, ast.Attribute) else
                    n.func.id if isinstance(n.func, ast.Name) else "unknown"
                    for n in ast.walk(tree) if isinstance(n, ast.Call)})
    return semantic_contract(task=task, inputs=0, outputs=0,
                             shape_spec=shape_spec, dtype=dtype, layout=layout,
                             reduction_axis=reduction_axis,
                             math_ops=calls + sorted(names),
                             output_writeback=output_writeback)


def classify_failure(stage: str, error: str) -> str:
    text = f"{stage}: {error}".lower()
    if ("semantic_contract_changed" in text or "proposal" in text
            or "unknown api" in text or "forbidden" in text
            or "import_source" in text or "unsupported tilelang api" in text):
        return "model_rejected"
    if "anchor" in text or "shape" in text or "evidence" in text or "binding" in text:
        return "controller_binding_error"
    if "compile" in text:
        return "compile"
    if "numeric" in text or "correctness" in text:
        return "numeric"
    if "performance" in text or "iqr" in text:
        return "performance"
    if "platform" in text or "docker" in text or "device" in text:
        return "platform"
    return stage or "controller"


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(predicate):
        return sum(bool(predicate(r)) for r in records) / len(records) if records else None
    mechanisms = {r.get("mechanism") for r in records if r.get("mechanism")}
    failures = Counter(r.get("failure_class") for r in records if r.get("failure_class"))
    return {
        "candidate_count": len(records),
        "candidate_entered_compile_rate": rate(lambda r: r.get("entered_compile")),
        "candidate_entered_timing_rate": rate(lambda r: r.get("entered_timing")),
        "correctness_pass_rate": rate(lambda r: r.get("correctness") in (True, "pass", "provisional_pass")),
        "unique_mechanism_count": len(mechanisms),
        "repair_success_rate": rate(lambda r: r.get("repair_success")),
        "feedback_valid_proposal_rate": rate(lambda r: r.get("valid_proposal")),
        "feedback_gain_rate": rate(lambda r: r.get("gain")),
        "model_rejection_rate": rate(lambda r: r.get("failure_class") == "model_rejected"),
        "input_tokens": sum(int(r.get("input_tokens", 0) or 0) for r in records),
        "output_tokens": sum(int(r.get("output_tokens", 0) or 0) for r in records),
        "request_seconds": sum(float(r.get("request_seconds", 0) or 0) for r in records),
        "failure_classification": dict(failures),
    }


__all__ = ["PROPOSAL_FIELDS", "canonical", "fingerprint", "semantic_contract",
           "execution_schedule", "contract_bundle", "schema", "validate_proposal",
           "apply_exact_edits", "has_shape_guard", "stable_edit",
           "extract_semantic_contract", "classify_failure",
           "aggregate_metrics"]
