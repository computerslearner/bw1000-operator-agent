"""Build an isolated v2 case manifest from the versioned shape registry.

This adapter intentionally does not alter the frozen v1 task loaders.  Runner
integration can bind this manifest after the v2 numerical and input manifests
are reviewed on BW1000.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from optimization.shape_registry import load_shape_spec, task_shapes, shape_set_digest


def build_rows(task_key: str, *, seeds: Sequence[int] = (2026, 2027), spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("v2 contract requires integer seeds")
    spec = load_shape_spec() if spec is None else spec
    rows = []
    for shape in task_shapes(task_key, spec=spec):
        for seed in seeds:
            rows.append({**shape, **dict(zip(shape["axes"], shape["values"])), "seed": seed, "pattern": "uniform",
                         "case_id": f"{shape['shape_id']}-uniform-s{seed}"})
    return rows


def contract_manifest(task_key: str, *, seeds: Sequence[int] = (2026, 2027), spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    spec = load_shape_spec() if spec is None else spec
    rows = build_rows(task_key, seeds=seeds, spec=spec)
    return {
        "schema_version": "thesis-dev-v2-contract",
        "shape_spec_version": spec["spec_version"],
        "shape_set_sha256": shape_set_digest(spec),
        "task_key": task_key,
        "seeds": list(seeds),
        "performance_shape_count": len(task_shapes(task_key, spec=spec)),
        "uniform_case_count": len(rows),
        "rows": rows,
        "specials": [
            {**shape, **dict(zip(shape["axes"], shape["values"])), "seed": None, "pattern": "zeros", "case_id": f"{shape['shape_id']}-zeros"}
            for shape in task_shapes(task_key, spec=spec) if shape["shape_id"] == "S02"
        ],
        "lifecycle_shape_id": "S01",
        "status": "contract_draft_requires_bw1000_input_freeze",
    }
