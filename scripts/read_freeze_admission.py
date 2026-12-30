"""Portable readout for multi-axis and named-axis compilation receipts."""
import hashlib
import math
from pathlib import Path
from statistics import median

from optimization.hip_multishape import HIPLaunchSpec, classify_operator_shape
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.read_qwen_measurements import checked_report, load_meta
from scripts.run_qwen_stability import ROOT, digest, require


def readout(receipt, spec):
    data, path = checked_report(receipt)
    bundle, meta = load_meta(data)
    shapes = load_shape_spec(ROOT / spec)
    require(shapes["spec_version"] == meta["shape_spec_version"], "different shape protocol")
    rows = task_shapes(data["task_key"], spec=shapes)
    ids = {r["shape_id"] for r in rows}
    timing = {r["shape_id"]: r for r in data["timing"]["shapes"]}
    cases = {r["shape_id"]: r for r in data["coverage"]}
    records = data["compile"]["shapes"]
    compiled = {tuple(row["shape"] if "shape" in row else
                      [row[axis] for axis in meta["axes"]]): row for row in records}
    require(set(timing) == set(cases) == ids and
            len(ids) == len(records) == len(compiled) == len(data["timing"]["shapes"])
            == len(data["coverage"]), "partial coverage")
    output = {}
    for row in rows:
        sid, dims = row["shape_id"], row["values"]
        t, c, b = timing[sid], cases[sid], compiled[tuple(dims)]
        require(t["values"] == c["values"] == dims and c["case_count"] > 0
                and c["correctness_status"] == "provisional_pass" and b["status"] == "passed"
                and t["primary_metric"] == "wall_group_mean_us", "shape receipt mismatch")
        rid = classify_operator_shape(data["task_key"], dims, custom_splits=meta["custom_splits"],
                                      regime_mode=meta["regime_mode"])["regime_id"]
        rid = rid if rid in meta["variants"] else "__default__"
        v = meta["variants"][rid]
        payload = bundle.files[v["hip_file"]]
        source = Path(b["generated_source"]).resolve()
        require(source.is_relative_to(path.parent / "generated") and payload.strip() in source.read_bytes(),
                "different generated source")
        item = {"regime": rid, "cases": c["case_count"], "generated_sha256": digest(source),
                "kernel_sha256": hashlib.sha256(payload).hexdigest(),
                "launch": HIPLaunchSpec.from_dict(v["launch_spec"]).resolve_for_dims(meta["axes"], dims, meta["arity"])}
        for side in ("reference", "candidate"):
            for metric, expected in (("wall_group_mean_us", 15), ("event_single_us", 150)):
                sample = t[side][metric]
                values = sample["samples_us"]
                require(len(values) == expected and all(math.isfinite(x) and x > 0 for x in values)
                        and math.isclose(median(values), sample["median_us"], abs_tol=.001), "timing sample mismatch")
                item[side + "_" + metric] = {"n": len(values), "median": sample["median_us"], "p90": sample["p90_us"]}
        output[sid] = item
    return {"task": data["task_key"], "candidate_id": data["source_candidate_id"], "spec": spec,
            "spec_sha256": digest(ROOT / spec), "report_sha256": digest(path), "shapes": output,
            "environment": data["environment_id"], "runner": data["runner_hash"],
            "timing_protocol": data["timing_protocol_id"], "formal_performance_eligible": False}
