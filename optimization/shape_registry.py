"""Versioned shape families for the hardware-aware optimization campaign.

The original v1 task cases remain frozen.  This registry is the v2 development
set used by the upgraded campaign.  A shape is an input contract, rather than
an arbitrary benchmark point, so its source and execution metadata travel with
the shape-set digest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from runner.contract import ROOT


SHAPE_SPEC_VERSION = "thesis-dev-v2-shapes"
PAIRED_AGENT_SHAPE_SPEC_VERSION = "paired-agent-holdout-v1"
HIP_V7_PILOT_HOLDOUT_SPEC_VERSION = "hip-v7-pilot-holdout-v1"
HIP_V7_FORMAL_HOLDOUT_SPEC_VERSION = "hip-v7-formal-holdout-v1"
HIP_GENERALIZATION_CHECK = "hip-generalization-development-check-v1"
SUPPORTED_SHAPE_SPEC_VERSIONS = {
    HIP_GENERALIZATION_CHECK,
    SHAPE_SPEC_VERSION,
    PAIRED_AGENT_SHAPE_SPEC_VERSION,
    HIP_V7_PILOT_HOLDOUT_SPEC_VERSION,
    HIP_V7_FORMAL_HOLDOUT_SPEC_VERSION,
}
BUCKETS = ("small", "medium", "large")
REQUIRED_FIELDS = {
    "shape_id", "bucket", "family", "source", "dtype", "layout", "stage", "axes", "values",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def shape_set_digest(spec: Mapping[str, Any]) -> str:
    """Return a stable digest for the versioned shape set."""
    payload = {"spec_version": spec.get("spec_version"), "tasks": spec.get("tasks")}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _shape_key(row: Mapping[str, Any]) -> tuple[int, ...]:
    values = row.get("values")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("shape values must be a sequence")
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("shape values must be positive integers")
    return tuple(values)


def validate_shape_set(spec: Mapping[str, Any], *, task_key: str | None = None) -> dict[str, Any]:
    """Validate one registered shape registry and return its immutable summary."""
    version = spec.get("spec_version")
    if version not in SUPPORTED_SHAPE_SPEC_VERSIONS:
        raise ValueError("unsupported shape specification version")
    rules = {
        HIP_GENERALIZATION_CHECK: {
            "task_count": 1,
            "shape_count": 3,
            "bucket_counts": {"small": 1, "medium": 1, "large": 1},
        },
        SHAPE_SPEC_VERSION: {
            "task_count": 10,
            "shape_count": 10,
            "bucket_counts": {"small": 2, "medium": 4, "large": 4},
        },
        PAIRED_AGENT_SHAPE_SPEC_VERSION: {
            "task_count": 3,
            "shape_count": 2,
            "bucket_counts": {"small": 0, "medium": 1, "large": 1},
        },
        HIP_V7_PILOT_HOLDOUT_SPEC_VERSION: {
            "task_count": 5,
            "shape_count": 2,
            "bucket_counts": {"small": 0, "medium": 1, "large": 1},
        },
        HIP_V7_FORMAL_HOLDOUT_SPEC_VERSION: {
            "task_count": 10,
            "shape_count": 2,
            "bucket_counts": {"small": 0, "medium": 1, "large": 1},
        },
    }[version]
    tasks = spec.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("shape specification must contain task records")
    if task_key is None and len(tasks) != rules["task_count"]:
        raise ValueError(f"{version} must contain exactly {rules['task_count']} tasks")
    selected = [row for row in tasks if task_key is None or row.get("task_key") == task_key]
    if task_key is not None and len(selected) != 1:
        raise ValueError("requested task is missing or duplicated in the shape registry")
    for task in selected:
        if not isinstance(task, Mapping) or not isinstance(task.get("task_key"), str):
            raise ValueError("invalid shape task record")
        shapes = task.get("shapes")
        if not isinstance(shapes, list) or len(shapes) != rules["shape_count"]:
            count_text = "ten" if version == SHAPE_SPEC_VERSION else str(rules["shape_count"])
            raise ValueError(f"{task['task_key']} must contain exactly {count_text} performance shapes")
        ids: set[str] = set()
        counts = {bucket: 0 for bucket in BUCKETS}
        for shape in shapes:
            if not isinstance(shape, Mapping) or not REQUIRED_FIELDS.issubset(shape):
                raise ValueError(f"{task['task_key']} contains an incomplete shape record")
            shape_id = shape["shape_id"]
            if not isinstance(shape_id, str) or not shape_id or shape_id in ids:
                raise ValueError(f"{task['task_key']} contains a duplicate or invalid shape id")
            ids.add(shape_id)
            bucket = shape["bucket"]
            if bucket not in BUCKETS:
                raise ValueError(f"invalid shape bucket {bucket!r}")
            counts[bucket] += 1
            axes = shape["axes"]
            values = shape["values"]
            if (not isinstance(axes, list) or not axes or len(axes) != len(values)
                    or any(not isinstance(axis, str) or not axis for axis in axes)):
                raise ValueError(f"invalid axes for {task['task_key']}/{shape_id}")
            _shape_key(shape)
            if shape["layout"] not in ("contiguous", "row_major", "column_major"):
                raise ValueError(f"unsupported layout for {task['task_key']}/{shape_id}")
            if not isinstance(shape["source"], str) or not shape["source"].strip():
                raise ValueError(f"shape source is required for {task['task_key']}/{shape_id}")
        if counts != rules["bucket_counts"]:
            raise ValueError(f"{task['task_key']} has an invalid bucket distribution")
    return {
        "spec_version": version,
        "shape_set_sha256": shape_set_digest(spec),
        "task_keys": [row["task_key"] for row in selected],
        "shape_counts": {task["task_key"]: {
            bucket: sum(row["bucket"] == bucket for row in task["shapes"])
            for bucket in BUCKETS
        } for task in selected},
    }


def load_shape_spec(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else ROOT / "configs/thesis_dev_v2_shapes.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    validate_shape_set(spec)
    spec["shape_set_sha256"] = shape_set_digest(spec)
    spec["source_path"] = str(path.resolve())
    return spec


def task_shapes(task_key: str, *, spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    spec = load_shape_spec() if spec is None else spec
    validate_shape_set(spec, task_key=task_key)
    task = next(row for row in spec["tasks"] if row["task_key"] == task_key)
    return [dict(row) for row in task["shapes"]]


def shape_profile(shape: Mapping[str, Any]) -> dict[str, Any]:
    """Return geometry and tail facts that are safe to expose to an Agent."""
    values = _shape_key(shape)
    axes = list(shape["axes"])
    tail = {axis: value % 16 for axis, value in zip(axes, values)}
    return {
        "shape_id": shape["shape_id"],
        "bucket": shape["bucket"],
        "family": shape["family"],
        "axes": axes,
        "values": list(values),
        "tail_mod_16": tail,
        "has_tail": any(value % 16 for value in values),
        "dtype": shape["dtype"],
        "layout": shape["layout"],
        "source": shape["source"],
        "stage": shape["stage"],
    }


def shape_matrix(task_key: str, *, spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    return [shape_profile(row) for row in task_shapes(task_key, spec=spec)]
