"""Q07 post-search probes. No model requests, candidate selection or writes to search trajectories."""
from __future__ import annotations

import os
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_forge_protocol import cohort, stem
from agent.hip_forge_runtime import evaluate, read, require, restore, sha
from analysis.hip_forge_evidence import device, verify_measurement
from analysis.hip_forge_mechanism import reversal
from analysis.hip_forge_safety import inspect_routes
from analysis.hip_forge_search_audit import trajectory, verify_pair
from optimization.candidates import CandidateStore
from optimization.hip_geometry_routing import graph_map, group_shapes, variant_for
from runner.contract import ROOT
from scripts.hip_forge import CPU, LiveBW1000EvaluationEngine, SPEC, deployment


def candidate_steps(audit):
    """One retained, changed, fixed-launch implementation per task. No performance ranking."""
    if not audit["eligible"] or not audit["release"] or audit["arm"] != "M":
        return []
    return [row for row in audit["rounds"] if row["promote"] and row.get("review") and row["retained"]
            and row.get("category") in ("source_pending_review", "isolated_slot_pending_review")
            and row["action"] in ("slot_patch", "custom_hip_patch")]


def fixed_contract(before, after, rid):
    def launch(v):
        return {k: x for k, x in v.launch_spec.to_dict().items() if k != "symbol"}
    a, b = variant_for(before, rid), variant_for(after, rid)
    return before.custom_splits == after.custom_splits and launch(a) == launch(b) and a.source_sha256 != b.source_sha256


def reload_change(out, audit, row):
    require(sha(out / "result.json") == audit["source"] and row in candidate_steps(audit), "wrong change")
    ctx = read(out / "context.json")
    n = row["round"]
    previous = (out / "start.json" if n == 1 else Path(read(out / f"round-{n-1:02d}/settled.json")["checkpoint"]))
    step = read(out / f"round-{n:02d}/settled.json")
    folder = Path(step["challenge"])
    facts = read(folder / "mechanism.json")["facts"]
    require(folder.resolve().is_relative_to(out.resolve()) and previous.resolve().is_relative_to(out.resolve())
            and step["checkpoint"] == str(folder / "confirmed.json") and row["diff"] == facts["source_diff"],
            "foreign or mismatched checkpoint")
    store = CandidateStore()
    parent, lhs = restore(previous, store, context=ctx)
    trial, rhs = restore(folder / "confirmed.json", store, context=ctx)
    require(facts["parent"] == row["parent_id"] == lhs["candidate_id"]
            and facts["child"] == row["selected"] == rhs["candidate_id"]
            and all(v["same_launch"] for v in facts["changes"].values()), "mixed source and launch")
    return parent, trial, lhs, rhs, facts


def nominate(task, *, root=ROOT):
    """Walk M in registered draw and round order, stopping at the first eligible fixed implementation."""
    require(task in cohort()["core"], "not a pre-registered task")
    for index in range(3):
        d = root.parent / "observations/q07" / (stem(task, index) + "M")
        audit = trajectory(d)
        for row in candidate_steps(audit):
            before, after, _, _, facts = reload_change(d, audit, row)
            if fixed_contract(before, after, row["target"]):
                return {"task": task, "index": index, "source": audit["source"], "round": row["round"],
                        "retained": row["retained"], "parent": facts["parent"], "child": facts["child"],
                        "diff": row["diff"], "target": row["target"], "slot": facts["slot"]}
    return None


def verify_result(out, audit, marker):
    """Restore the final portfolio from its sealed source, including the exact public route."""
    ctx = read(out / "context.json")
    run = read(out / "result.json")
    require(audit["source"] == sha(out / "result.json") and audit["eligible"] and audit["release"]
            and audit["arm"] == "M" and ctx == run["context"]
            and Path(run["initial"]["selected"]) == marker and marker.resolve().is_relative_to(out.resolve()),
            "no eligible sealed result")
    port, receipt = restore(marker, CandidateStore(), context=ctx)
    require(audit["candidate"] == receipt["candidate_id"] and audit["report"] == run["initial"]["final"]["report_sha256"],
            "wrong delivered candidate")
    return port, receipt


def worker(task, folder, selection, *, mode):
    """Called after the supervisor's device lock and five-sample admission, in a bound subprocess."""
    from runner.device import verify_assigned_device

    cfg = cohort()
    env = cfg["tasks"][task]
    card = env["card"]
    commit, _ = deployment(ROOT)
    folder = Path(folder)
    require(folder.resolve().is_relative_to(ROOT.parent / "observations/q07-checks") and
            mode in ("reversal", "recovery") and os.environ.get("HIP_VISIBLE_DEVICES") == str(card)
            and os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1"
            and os.sched_getaffinity(0) == {CPU[card]} and verify_assigned_device()["pci_bus_id"] == env["pci"],
            "wrong diagnostic scope or worker")
    proof = folder / "device-selection.json"
    device(proof, env)
    engine = LiveBW1000EvaluationEngine(task_key=task, selected_card=read(proof)["selected"], bound_env=dict(os.environ),
                                       shape_spec=SPEC, cpu_affinity=[CPU[card]], holdout_spec=folder / "no-holdout")
    index = selection["index"]
    out = ROOT.parent / "observations/q07" / (stem(task, index) + "M")
    audit = trajectory(out)
    require(audit["source"] == selection["source"] and audit["commit"] == commit, "wrong selected trajectory")
    base = {"mode": mode, "task": task, "index": index, "commit": commit, "source": audit["source"],
            "pci": env["pci"], "cpu": CPU[card], "selection": digest(selection), "requests": 0,
            "writeback": False, "formal_performance_eligible": False}
    if mode == "recovery":
        marker = Path(read(out / "result.json")["initial"]["selected"])
        port, receipt = verify_result(out, audit, marker)
        require(not inspect_routes(port), "source review blocks this recovery")
        fresh, status = evaluate(engine, port, folder / "reload", reference=read(receipt["report"]))
        require(status.passed and fresh["candidate_id"] == selection["candidate"] == audit["candidate"],
                "recovery failure")
        raw = verify_measurement(fresh, port, previous=read(receipt["report"]))
        require(graph_map(raw) == graph_map(read(receipt["report"])), "changed dispatch")
        base.update(snapshot=sha(marker), report=sha(fresh["report"]), candidate=audit["candidate"],
                    graphs=digest(graph_map(raw)), cases=fresh["cases"], wall=fresh["wall"])
    else:
        require(selection == nominate(task), "not first matched implementation")
        row = audit["rounds"][selection["round"]-1]
        parent, trial, left, right, facts = reload_change(out, audit, row)
        require(not inspect_routes(parent) and not inspect_routes(trial), "source review blocks this reversal")
        rid = row["target"]
        check = reversal(engine, parent, trial, left, right, rid, folder / "probe", slot=facts["slot"])
        target = [r["shape_id"] for r in group_shapes(trial)[rid]]
        decision = verify_pair(folder / "probe/paired", check["undo"], right, target, env, set())
        require(check["measured"] == decision, "reversal comparison drift")
        base.update(round=row["round"], source_diff=facts["source_diff"], changes=target,
                    undo=check["undo"]["report_sha256"], scope=check["scope"], measured=decision["shapes"],
                    raw=sha(folder / "probe/reversal.json"), algorithm_claim=False)
    require(sha(out / "result.json") == base["source"], "changed result")
    save(folder / "verified.json", base)
    return base
