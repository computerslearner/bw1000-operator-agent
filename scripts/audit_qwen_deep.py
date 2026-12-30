"""Independent, no-network audit of the Qwen family trials and all paired decisions."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics

from optimization.hip_multishape import partition_task_shapes
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.confirm_qwen_stability import HOLDOUT
from scripts.qwen_edge import FAMILY, OPTIONS as EDGES
from scripts.qwen_fast_reduce import WAVE_ID
from scripts.qwen_wave import OPTIONS
from scripts.run_qwen_spill import REMAPS, PARENT_ID, PROFILE, resources_ok
from scripts.run_qwen_families import FUSED, FUSED_ID, FUSED_OPTIONS, REDUCE, SPLITS, pick
from scripts.run_qwen_matrix import PARENT, TASK, shape_ids
from scripts.run_qwen_reduction import CHOICES
from scripts.run_qwen_stability import MODEL, PCI, ROOT, SPEC, check_scan, decisions, digest, read, require, save
from scripts.summarize_qwen_stability import binding, leaf_ids

ARCHIVE = ROOT / "流程/实施证据/hip_forge_qwen_deep"
BUDGETS = {"matrix": OPTIONS, "edge": tuple(EDGES), "fused": FUSED_OPTIONS, "spill": tuple(REMAPS),
           "packed": ("history", "packed", "wide256")}


def check_pair(path, scopes, seen):
    w = read(path / "windows.json")
    leaves = leaf_ids(w)
    require(not (leaves & seen) and len(leaves) == 5 * sum(map(len, scopes.values())),
            "reused measurement or incomplete scope")
    seen.update(leaves)
    for item in w:
        require(set(item["report"]["per_shape_sha256"]) == set(item["summary"]["shapes"]),
                "report binding drift")
        for v in item["summary"]["shapes"].values():
            require(math.isclose(v["speedup"], v["reference"]["median_us"] / v["candidate"]["median_us"],
                                 rel_tol=1e-6), "incorrect paired ratio")
    result = decisions(w, scopes)
    require(result == read(path / "verdict.json"), "decision drift")
    return result


def summarize_speeds(measured):
    values = [v["vs_pytorch"] for v in measured["shapes"].values()]
    return {"id": measured["id"], "n": len(values), "geomean": statistics.geometric_mean(values),
            "ge_1_5": sum(v >= 1.5 for v in values), "below_1": sum(v < 1 for v in values),
            "minimum": min(values)}


def check_full(p, label, spec, task, measured, records, seen):
    receipt = read(p / label / "eval_receipt.json")
    rec = records.pop(label)
    require(receipt["report_sha256"] == measured["report_sha256"] == rec["report_sha256"]
            and rec["report_sha256"] not in seen and receipt["status"] == "provisional_pass"
            and not receipt["check_only"] and receipt["device_pci"] == PCI
            and receipt["candidate_id"] == measured["id"] == rec["candidate_id"]
            and rec["task"] == task and rec["spec"] == spec and rec["spec_sha256"] == digest(ROOT / spec)
            and rec["formal_performance_eligible"] is False, "unbound full evaluation")
    seen.add(receipt["report_sha256"])
    ids = {r["shape_id"] for r in task_shapes(task, spec=load_shape_spec(ROOT / spec))}
    require(set(measured["shapes"]) == set(rec["shapes"]) == ids, "partial shape set")
    for sid, v in measured["shapes"].items():
        obs = rec["shapes"][sid]
        require(obs["cases"] > 0 and v["candidate_us"] > 0 and v["pytorch_us"] > 0,
                "missing trials")
        for side, field in (("candidate", "candidate_us"), ("reference", "pytorch_us")):
            wall = obs[side + "_wall_group_mean_us"]
            require(abs(wall["median"] - v[field]) < .001 and wall["n"] == 15
                    and obs[side + "_event_single_us"]["n"] == 150, "wrong sample protocol")
        require(math.isclose(v["vs_pytorch"], v["pytorch_us"] / v["candidate_us"], rel_tol=.002),
                "incorrect full ratio")
    return summarize_speeds(measured)


def verify_scope(ref, mixed, scopes):
    expected = {s for ids in scopes.values() for s in ids}
    changed = {s for s, row in ref["shapes"].items() if row["source"] != mixed["shapes"][s]["source"]}
    require(expected == changed, "unexpected source change")


def audit_repair(p, seen):
    binding(p)
    policy = read(p / "policy.json")
    require(policy["model"] == MODEL and policy["requests"] == 1 and policy["choice"] == "wave_pair"
            and policy["status"] == "selected" and policy["response_sha256"], "unbound Qwen policy")
    decision = read(p / "decision.json")
    plan = read(p / "plan.json")
    records = read(p / "readout.json")
    summary = {}
    for name in CHOICES:
        gate = read(p / name / "gate.json")
        require(gate["stage"] == "verified" and gate["passed"]
                and gate["source"] == plan["variants"][name]["source"], "unverified validation")
        for file, label, spec in (("main", "full", SPEC), ("holdout", "holdout", HOLDOUT)):
            arm = read(p / (file + ".json"))[name]
            summary.setdefault(file, {})[name] = check_full(p, name + "/" + label, spec, REDUCE, arm, records, seen)
    groups = shape_ids(partition_task_shapes(REDUCE, task_shapes(REDUCE, spec=load_shape_spec(ROOT / SPEC))))
    verdict = check_pair(p, groups, seen)
    require(not records and decision["groups"] == groups and decision["model_choice"] == policy["choice"]
            and decision["model_choice_validated"] is True and summary["main"]["wave_pair"]["id"] == WAVE_ID
            and verdict["whole_task_eligible"] == decision["whole_wave_eligible"], "invalid repair result")
    return {**summary, "policy": policy, "whole_wave_eligible": decision["whole_wave_eligible"]}


def audit_stage(p, name, seen, upstream=None):
    binding(p)
    records = read(p / "readout.json")
    plan = read(p / "plan.json")
    task = plan["task"]
    require(plan["formal_performance_eligible"] is False and tuple(plan["options"]) == BUDGETS[name],
            "changed trial budget")
    expected = {"matrix": (TASK, PARENT), "edge": (TASK, upstream["selected_id"] if upstream else None),
                "spill": (FUSED, PARENT_ID), "fused": (FUSED, FUSED_ID), "packed": (REDUCE, WAVE_ID)}
    require((task, plan["parent"]) == expected[name], "lineage mismatch")
    rows = task_shapes(task, spec=load_shape_spec(ROOT / SPEC))
    groups = shape_ids(partition_task_shapes(task, rows, custom_splits=SPLITS if name in ("fused", "spill") else ()))
    targets = plan["groups"]
    wanted = {"matrix": {"medium_cu_fill", FAMILY}, "edge": {FAMILY},
              "fused": {r["child_regime"] for r in SPLITS}, "packed": set(groups) - {"decode_short"}}
    if name == "spill":
        wanted[name] = wanted["fused"]
        require(plan["profile_sha256"] == PROFILE == digest(p.parent / "fused/readout.json"), "unbound spill")
    require(targets == {k: groups[k] for k in wanted[name]}, "partial family")
    reference = read(p / "reference.json")
    require(reference["id"] == plan["parent"], "different reference")
    check_full(p, "parent", SPEC, task, reference, records, seen)
    results, failures, screened = {}, {}, {}
    for option in plan["options"]:
        folder = p / option
        scopes = targets
        if name in ("fused", "packed", "edge", "spill"):
            checks = ({FAMILY: read(folder / "gate.json")} if name == "edge" else read(folder / "gates.json"))
            allowed = {"wide_aligned"} if option == "wide256" else set(targets)
            require(set(checks) == allowed, "partial validation")
            for k, v in checks.items():
                require(v["passed"] == (v["stage"] == "verified"), "invalid gate")
                if name == "spill" and v["passed"]:
                    require(resources_ok(v["isa"]), "unqualified resources")
                if name != "edge":
                    require(v["source"] == plan["variants"][option][k]["source"], "source mismatch")
                if not v["passed"]:
                    failures[option + "/" + k] = v["stage"]
            scopes = {k: targets[k] for k in checks if checks[k]["passed"]}
            if not scopes:
                continue
        measured = read(folder / "main.json")
        check_full(p, option + "/mixed", SPEC, task, measured, records, seen)
        verify_scope(reference, measured, scopes)
        screened[option] = measured
        results[option] = check_pair(folder, scopes, seen)
    choice = pick(results, targets)
    result = read(p / "result.json")
    require(choice == read(p / "selection.json") == result["selection"], "selection drift")
    output = {"selection": choice, "failed": failures, "selected_id": plan["parent"]}
    approved = False
    if choice:
        folder = p / "confirmation"
        combined = dict(choice)
        baseline = plan["parent"]
        if name == "edge":
            require(plan["kept"] == upstream["selection"] and FAMILY not in upstream["selection"],
                    "overlapping stages")
            combined.update(plan["kept"])
            baseline = PARENT
        scopes = {k: groups[k] for k in combined}
        for label, spec in (("main", SPEC), ("holdout", HOLDOUT)):
            doc = read(folder / (label + ".json"))
            prefix = "confirmation/" + ("holdout-" if spec == HOLDOUT else "")
            output[label] = {k: check_full(p, prefix + k, spec, task, doc[k], records, seen)
                             for k in ("parent", "mixed")}
            if spec == SPEC:
                require(doc["parent"]["id"] == baseline, "different confirmation baseline")
                verify_scope(doc["parent"], doc["mixed"], scopes)
                for rid, ids in scopes.items():
                    chosen = screened[choice[rid]] if rid in choice else reference
                    for sid in ids:
                        require(chosen["shapes"][sid]["source"] == doc["mixed"]["shapes"][sid]["source"],
                                "confirmation source drift")
        verdict = check_pair(folder, scopes, seen)
        approved = verdict["whole_task_eligible"]
        output["paired"] = {k: v["speedups"] for k, v in verdict["global_assessment"]["shapes"].items()}
        if approved:
            output["selected_id"] = output["main"]["mixed"]["id"]
    require(not records and result["status"] == ("confirmed" if approved else "retain_parent")
            and result["formal_performance_eligible"] is False, "invalid promotion")
    return {**output, "confirmed": approved}


def audit(root):
    check_scan(root)
    seen = set()
    snapshot = read(root / "snapshot.json")
    require(snapshot["identity"]["pci_bus_id"] == PCI and snapshot["identity"]["wavefront_size"] == 64
            and snapshot["identity"]["arch_family"] == "gfx936", "inconsistent hardware")
    summary = {"schema": "qwen-deep-v1", "formal_performance_eligible": False,
               "reduce": audit_repair(root / "reduce", seen)}
    for name in BUDGETS:
        summary[name] = audit_stage(root / name, name, seen, summary.get("matrix"))
    summary["unique_reports"] = len(seen)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARCHIVE)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    computed = audit(args.root)
    target = args.root / "summary.json"
    if args.create:
        save(target, computed)
    require(computed == read(target), "saved summary drift")
    print("verified", computed["unique_reports"], "distinct reports")
