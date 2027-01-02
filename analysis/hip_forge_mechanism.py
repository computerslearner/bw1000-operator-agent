"""Distinguish observed execution changes from claims of algorithmic novelty."""
from __future__ import annotations

from dataclasses import replace
import difflib
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_forge_local import PREFIX, replay_loop
from agent.hip_forge_runtime import evaluate, read, require, sha
from optimization.hip_forge_gates import measure, replay
from optimization.hip_geometry_routing import group_shapes, variant_for, verify_routes
from optimization.hip_gfx936_library import apply_slot_patch, extract_slots
from optimization.hip_v7_preflight import preflight_hip_variant_v7


def classify(*, action, same_code, same_launch, before=None, after=None, slot=None):
    """An action alone can only establish provenance, never a novel algorithm."""
    if same_code and same_launch:
        return "equivalent_execution"
    if action == "split":
        return "geometry_route"
    if action == "instantiate_skeleton":
        if before is not None and after is not None:
            structure = ("precision", "pipeline", "cache_mode", "accum_mode", "b_layout")
            if all(before.get(k) == after.get(k) for k in structure):
                return "parameter_change"
        return "catalog_selection"
    if action in ("slot_patch", "custom_hip_patch"):
        if same_code:
            return "launch_only"
        if same_launch and slot:
            return "isolated_slot_pending_review"
        return "source_pending_review" if same_launch else "mixed_source_launch"
    return "unknown"


def claim_allowed(record, review):
    """Independent review can narrow a claim; a source action or isolated speed ratio cannot."""
    if (not record.get("eligible_for_review") or not record.get("retained")
            or not record.get("source_diff") or not record.get("executed_shapes")
            or not record.get("independent_gain") or record.get("controlled")):
        return "none"
    if not (review and review.get("reviewer") and review.get("parent") == record["parent"]
            and review.get("child") == record["child"] and review.get("before_steps")
            and review.get("after_steps") and review.get("reviewed_diff") == record["source_diff"]
            and review.get("catalog_excluded") is True and review.get("isolated_reversal_verified") is True):
        return "pending"
    return review["type"] if review.get("type") in ("implementation", "algorithm_steps") else "pending"


def difference(parent, trial, *, left, right, rid, action, before=None, after=None):
    prior = variant_for(parent, rid)
    variant = variant_for(trial, rid)
    require(left["candidate_id"] != right["candidate_id"]
            and all(left[k] == right[k] for k in ("pci", "input_hash", "environment_id")),
            "unmatched comparison")
    for side in (left, right):
        require(side["status"] == "provisional_pass" and sha(side["report"]) == side["report_sha256"],
                "unverified report")
    a = verify_routes(parent, read(left["report"]))
    b = verify_routes(trial, read(right["report"]))
    require(set(a) == set(b), "incomplete device comparison")
    delta = {}
    for sid in sorted(a):
        lhs, rhs = a[sid], b[sid]
        if lhs["code_and_launch_sha256"] == rhs["code_and_launch_sha256"]:
            continue
        def launch(g):
            return [{k: v for k, v in c.items() if k != "symbol"} for c in g["calls"]], g["workspace"]
        delta[sid] = {"before": lhs["graph_sha256"], "after": rhs["graph_sha256"],
                      "same_launch": launch(lhs) == launch(rhs),
                      "same_text": bool(all(lhs["text_sha256"]) and lhs["text_sha256"] == rhs["text_sha256"]),
                      "static_before": lhs.get("resources"), "static_after": rhs.get("resources")}
    same_launch = all(r["same_launch"] for r in delta.values())
    same_code = all(r["same_text"] for r in delta.values())
    diff = "".join(difflib.unified_diff(prior.hip_source.splitlines(True),
                                        variant.hip_source.splitlines(True), "parent", "proposal"))
    slot = variant.primitive_id.split("+slot:")[-1] if action == "slot_patch" else None
    if slot:
        require(prior.launch_spec == variant.launch_spec and parent.custom_splits == trial.custom_splits,
                "slot changed dispatch")
        if slot.startswith(PREFIX):
            replay_loop(prior.hip_source, variant.hip_source, slot)
        else:
            patched = apply_slot_patch(prior.hip_source, slot, extract_slots(variant.hip_source)[slot]["body"])
            require(patched == variant.hip_source, "nonlocal slot edit")
    label = classify(action=action, same_code=same_code, same_launch=same_launch, before=before,
                     after=after, slot=slot)
    return {"category": label, "action": action, "parent": left["candidate_id"],
            "child": right["candidate_id"], "source_diff": digest(diff) if diff else None,
            "executed_shapes": sorted(delta), "changes": delta, "slot": slot,
            "eligible_for_review": bool(delta and diff and not same_code
                                        and action in ("slot_patch", "custom_hip_patch"))}, diff


def undo_candidates(rows):
    """Only promoted, executable edits at unchanged launch geometry admit a local inverse."""
    return [r for r in rows if r.get("promote") and r.get("action") in ("slot_patch","custom_hip_patch")
            and r.get("isa_delta") and all(v["same_launch"] for v in r["isa_delta"].values())
            and any(not v["same_text"] for v in r["isa_delta"].values())]


def undo_run(engine, start, context, out):
    from agent.hip_forge_runtime import restore
    from analysis.hip_forge_mainline import audit
    audited = audit(start)
    run = read(start/"result.json")
    ctx, result = run["context"],run["initial"]
    require(ctx["arm"]=="M" and all(ctx[k]==context[k] for k in ("task_key","pci","commit","task_hash")),
            "foreign undo parent or PCI")
    def load(marker):
        return restore(Path(marker),engine.store,context=ctx,allow_assisted=ctx["p0"]=="B",read_only=True)
    final,_ = load(result["selected"])
    rows = result["rounds"]
    eligible = []
    for record in undo_candidates(rows):
        i, rid = record["round"],record["target"]
        trial,right = load(record["checkpoint"])
        if variant_for(final,rid) != variant_for(trial,rid):
            continue
        parent,left = load(rows[i-2]["checkpoint"] if i>1 else start/"start.json")
        require(record["parent_id"] == left["candidate_id"] and left["pci"] == right["pci"] == ctx["pci"],
                "unpaired source edit")
        facts,_ = difference(parent,trial,left=left,right=right,rid=rid,action=record["action"])
        if facts["eligible_for_review"]:
            eligible.append((i,parent,trial,left,right,rid,facts["slot"]))
    summary = dict(origin="local_undo",source=audited["source"],eligible=len(eligible),
                   model_requests=0,search_writeback=False,formal_performance_eligible=False)
    if eligible:
        i,parent,trial,left,right,rid,slot = eligible[0]
        summary.update(round=i,comparison=reversal(engine,parent,trial,left,right,rid,out/"comparison",slot=slot))
    return summary


def reversal(engine, parent, trial, left, right, rid, folder: Path, *, slot=None):
    """Compile an actual revert. Fixed-launch edits only. Never return an installable portfolio."""
    before, after = variant_for(parent, rid), variant_for(trial, rid)
    def fields(variant):
        return {k: v for k, v in variant.launch_spec.to_dict().items() if k != "symbol"}
    require(fields(before) == fields(after) and trial.custom_splits == parent.custom_splits,
            "mixed launch and source changes require a separate matched experiment")
    if slot:
        src = (replay_loop(before.hip_source, after.hip_source, slot) if slot.startswith(PREFIX)
               else apply_slot_patch(after.hip_source, slot, extract_slots(before.hip_source)[slot]["body"]))
        require(src == before.hip_source, "slot reversal changed unrelated code")
    ids = [r["shape_id"] for r in group_shapes(trial)[rid]]
    graphs = verify_routes(parent, read(left["report"]))
    undo = trial.with_variant(replace(before, regime_id=rid))
    gate = preflight_hip_variant_v7(undo.abi, variant_for(undo, rid), group_shapes(undo)[rid],
                                   custom_splits=undo.custom_splits)
    require(gate.passed, "reverted variant is not valid")
    reverted, status = evaluate(engine, undo, folder / "reverted", reference=read(right["report"]))
    require(status.passed and verify_routes(undo, read(reverted["report"])) == graphs,
            "recompiled reversal failed to restore execution")
    decision = measure(engine, reverted, right, ids, folder / "paired")
    require(decision == replay(folder / "paired"), "unreplayable reversal")
    data = {"parent": left["candidate_id"], "child": right["candidate_id"], "undo": reverted,
            "scope": "slot" if slot else "whole_implementation", "slot": slot, "measured": decision,
            "search_writeback": False, "algorithm_claim": False}
    save(folder / "reversal.json", data)
    return data
