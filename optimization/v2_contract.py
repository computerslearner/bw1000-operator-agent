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


def special_cases(task_key, spec):
    shapes = {s["shape_id"]: s for s in task_shapes(task_key, spec=spec)}
    probes = []
    if "S02" in shapes:
        probes.append(("S02", "zeros"))
    else:
        ordered = list(shapes)
        probes.append((ordered[0], "zeros"))
        if len(ordered) > 1:
            probes.append((ordered[-1], "tail_probe"))
    if task_key == "reduce_sum_v1":
        if "M04" in shapes:
            probes.extend([("M04", "tail_probe"), ("M04", "cancel_tail")])
        if "L03" in shapes:
            probes.append(("L03", "row_tags"))
        if "L04" in shapes:
            probes.append(("L04", "ones"))
        if "H02" in shapes:
            probes.extend([("H02", "cancel_tail"), ("H02", "ones")])
    if task_key == "softmax_v1":
        if "M04" in shapes:
            probes.append(("M04", "tail_probe"))
        for sid in ("L01", "L02", "L04"):
            if sid in shapes:
                probes.append((sid, "alternating_peak"))
        if "H02" in shapes:
            probes.append(("H02", "alternating_peak"))
    cases = []
    for key, pattern in probes:
        shape = shapes[key]
        cases.append({**shape, **dict(zip(shape["axes"], shape["values"])),
                      "seed": None, "pattern": pattern, "case_id": f"{key}-{pattern}"})
    return cases


def softmax_probe(row):
    """Peak at opposite ends of adjacent rows, within the FP16 dev domain."""
    import torch
    if row["pattern"] != "alternating_peak":
        raise ValueError("unknown softmax witness")
    x = torch.full((row["M"], row["N"]), -1, dtype=torch.float16)
    x[::2, -1] = 1
    x[1::2, 0] = 1
    return (x,)


def reduce_probe(row):
    """Exact FP16 witnesses with analytically known FP32 sums."""
    import torch
    x = torch.ones((row["M"], row["N"]), dtype=torch.float16)
    if row["pattern"] == "cancel_tail":
        x[:, 1::2] = -1
        x[:, -1] = 0.75
    elif row["pattern"] == "row_tags":
        # Encode each row exactly, including indices above the FP16 integer limit.
        ids = torch.arange(row["M"])
        x.zero_()
        x[:, 0] = ids % 64
        x[:, -1] = (ids // 64) * 64
    elif row["pattern"] != "ones":
        raise ValueError("unknown reduction witness")
    return (x,)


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
        "specials": special_cases(task_key, spec),
        "lifecycle_shape_id": "S01",
        "status": "contract_draft_requires_bw1000_input_freeze",
    }
