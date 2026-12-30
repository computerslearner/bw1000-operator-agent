"""Extract portable measurements and optional static gfx936 assembly from bound reports."""
from __future__ import annotations

import argparse
import ast
import hashlib
import math
from pathlib import Path
import statistics

from optimization.candidates import CandidateStore
from optimization.hip_compiler import DTKHipccBackend
from optimization.hip_isa_pmc import analyze_gfx936_assembly
from optimization.hip_multishape import HIPLaunchSpec, classify_operator_shape
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.confirm_qwen_stability import HOLDOUT
from scripts.run_qwen_stability import ROOT, PCI, SPEC, check_scan, digest, read, require, save


def checked_report(receipt):
    r = read(receipt)
    p = Path(r["report_path"]).resolve()
    require(p.is_relative_to(ROOT / "reports/evaluations") and digest(p) == r["report_sha256"],
            "foreign or changed evaluation")
    data = read(p)
    require(data["source_candidate_id"] == r["candidate_id"] and not r["check_only"] and
            data["device"]["pci_bus_id"] == r["device_pci"] == PCI and
            data["status"] == r["status"] == data["correctness"]["status"] == "provisional_pass"
            and data["timing"]["status"] == "diagnostic_measured" and
            data["formal_performance_eligible"] is False and not data["is_fixture"],
            "invalid full evaluation")
    return data, p


def load_meta(data):
    bundle = CandidateStore().load(data["source_candidate_id"], task_key=data["task_key"],
                                   task_hash=data["task_hash"])
    require(bundle.manifest_sha256 == data["source_manifest_sha256"], "manifest drift")
    meta = ast.literal_eval(bundle.files["hip_portfolio_config.py"].decode()
                            .split("PORTFOLIO_META =", 1)[1].strip())
    require(meta["task_key"] == data["task_key"] and meta["task_hash"] == data["task_hash"],
            "incompatible task")
    return bundle, meta


def full_readout(receipt, out, profile_ids=()):
    data, p = checked_report(receipt)
    bundle, meta = load_meta(data)
    specs = [s for s in (SPEC, HOLDOUT) if load_shape_spec(s)["spec_version"] == meta["shape_spec_version"]]
    require(len(specs) == 1, "unregistered shape set")
    spec = specs[0]
    rows = task_shapes(data["task_key"], spec=load_shape_spec(spec))
    ids = {r["shape_id"] for r in rows}
    require(set(profile_ids) <= ids, "unknown profile shape")
    timed = {v["shape_id"]: v for v in data["timing"]["shapes"]}
    coverage = {v["shape_id"]: v for v in data["coverage"]}
    compiled = {tuple(v["shape"]): v for v in data["compile"]["shapes"]}
    require(set(timed) == set(coverage) == ids and len(ids) == len(data["timing"]["shapes"])
            == len(data["coverage"]) == len(compiled) == len(rows), "partial results")
    summary = {}
    for row in rows:
        sid, dims = row["shape_id"], row["values"]
        t, c, build = timed[sid], coverage[sid], compiled[tuple(dims)]
        require(t["values"] == c["values"] == dims and c["case_count"] > 0 and
                c["correctness_status"] == "provisional_pass" and build["status"] == "passed"
                and t["primary_metric"] == "wall_group_mean_us", "measurement drift")
        rid = classify_operator_shape(data["task_key"], dims, custom_splits=meta["custom_splits"],
                                      regime_mode=meta["regime_mode"])["regime_id"]
        if rid not in meta["variants"]:
            rid = "__default__"
        v = meta["variants"][rid]
        plan = HIPLaunchSpec.from_dict(v["launch_spec"]).resolve_for_dims(meta["axes"], dims, meta["arity"])
        source = Path(build["generated_source"]).resolve()
        require(source.is_relative_to(p.parent / "generated") and
                bundle.files[v["hip_file"]].strip() in source.read_bytes(), "unmatched generated source")
        item = {"regime": rid, "cases": c["case_count"], "generated_sha256": digest(source),
                "kernel_sha256": hashlib.sha256(bundle.files[v["hip_file"]]).hexdigest(),
                "launch": plan, "primitive": v["primitive_id"]}
        for side in ("reference", "candidate"):
            for key in ("wall_group_mean_us", "event_single_us"):
                metrics = t[side][key]
                samples = metrics["samples_us"]
                require(all(math.isfinite(x) and x > 0 for x in samples) and math.isclose(
                        statistics.median(samples), metrics["median_us"], abs_tol=.001), "bad median")
                item[side + "_" + key] = {"n": len(samples), "median": metrics["median_us"],
                                          "p90": metrics["p90_us"]}
        if sid in profile_ids:
            artifact = DTKHipccBackend().compile_code_object(source.read_text(), out / "isa", sid,
                                                             emit_assembly=True)
            require(artifact.asm_text, "missing ISA")
            item["isa"] = analyze_gfx936_assembly(artifact.asm_text, block_threads=math.prod(plan["block"]),
                                                 dynamic_lds_bytes=plan["shared"],
                                                 is_matmul=data["task_key"] == "matmul_v1")
            item["assembly_sha256"] = digest(out / "isa" / (sid + ".s"))
        summary[sid] = item
    return {"task": data["task_key"], "candidate_id": data["source_candidate_id"], "spec": spec,
            "spec_sha256": digest(ROOT / spec), "report_sha256": digest(p), "shapes": summary,
            "environment": data["environment_id"], "runner": data["runner_hash"],
            "timing_protocol": data["timing_protocol_id"], "formal_performance_eligible": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", nargs="*", default=[])
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for receipt in sorted(run.rglob("eval_receipt.json")):
        if read(receipt)["check_only"]:
            continue
        label = str(receipt.parent.relative_to(run))
        wanted = args.profile if "holdout" not in label else ()
        records[label] = full_readout(receipt, out / label, wanted)
        print(label, len(records[label]["shapes"]), flush=True)
    require(records, "empty readout")
    save(out / "readout.json", records)
    check_scan(out)


if __name__ == "__main__":
    main()
