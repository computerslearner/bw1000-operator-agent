"""Read-only mechanism choices; records never contain current performance gains."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2"

_SHAPES = {
    "layernorm_compat_v1": {"L02": [2048, 4096], "L03": [4096, 1024]},
    "matmul_v1": {"L02": [1024, 1024, 1024], "L01": [512, 512, 512]},
    "reduce_sum_v1": {"L01": [512, 4096], "M03": [1024, 256]},
}


def _evidence(path: str) -> dict[str, Any]:
    absolute = EVIDENCE_ROOT / path
    return {"path": str(absolute), "sha256": hashlib.sha256(absolute.read_bytes()).hexdigest()
            if absolute.is_file() else None,
            "available": absolute.is_file()}


_CATALOG = {
    "layernorm_compat_v1": [
        {"mechanism": "vectorized_load", "shape_ids": ["L02", "L03"], "status": "allowed", "evidence": _evidence("adaptive-04/adaptive04-summary.json")},
        {"mechanism": "reduction_mapping", "shape_ids": ["L02", "L03"], "status": "allowed", "evidence": _evidence("adaptive-04/adaptive04-summary.json")},
        {"mechanism": "row_cache", "shape_ids": ["L02", "L03"], "status": "allowed_history", "evidence": _evidence("adaptive-03/adaptive-03-summary.json")},
    ],
    "matmul_v1": [
        {"mechanism": "lds_reuse", "shape_ids": ["L02", "L01"], "status": "allowed", "evidence": _evidence("adaptive-04/adaptive04-summary.json")},
        {"mechanism": "mma", "shape_ids": ["L02", "L01"], "status": "allowed", "evidence": _evidence("adaptive-03/adaptive-03-summary.json")},
        {"mechanism": "pipeline", "shape_ids": ["L02", "L01"], "status": "unverified", "evidence": _evidence("adaptive-03/adaptive-03-summary.json")},
    ],
    "reduce_sum_v1": [],
}


def catalog_for(task: str, shape_id: str, dims: list[int]) -> dict[str, Any]:
    if task not in _SHAPES:
        raise ValueError("task is not registered in mechanism catalog")
    expected = _SHAPES[task].get(shape_id)
    if expected is None or list(dims) != expected:
        raise ValueError("shape does not match registered catalog entry")
    entries = [dict(item) for item in _CATALOG[task] if shape_id in item.get("shape_ids", [])]
    return {"schema_version": "mechanism-catalog-v1", "task": task, "shape_id": shape_id,
            "dims": list(dims), "entries": entries,
            "source_evidence": _evidence("adaptive-03/adaptive-03-summary.json"),
            "feedback_registered": task != "reduce_sum_v1",
            "optimization_advice": None if task == "reduce_sum_v1" else "use only registered mechanisms"}


def validate_catalog_record(record: dict[str, Any]) -> None:
    if record.get("schema_version") != "mechanism-catalog-v1" or not record.get("task"):
        raise ValueError("invalid mechanism catalog schema")
    if not record.get("source_evidence", {}).get("sha256"):
        raise ValueError("catalog lacks source evidence hash")
    for entry in record.get("entries", []):
        if not entry.get("evidence", {}).get("path") or not entry["evidence"].get("sha256"):
            raise ValueError("mechanism entry lacks source evidence hash")
        if entry.get("status") not in {"allowed", "allowed_history", "unverified"}:
            raise ValueError("unknown mechanism status")


__all__ = ["catalog_for", "validate_catalog_record"]
