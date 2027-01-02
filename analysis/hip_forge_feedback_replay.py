"""Post-search, paired Judge probes. The trajectories are immutable and never resumed here."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_forge_protocol import cohort
from agent.hip_forge_roles import (
    JUDGE, ModelFailure, choices, invoke, judge_schema, validate,
)
from agent.hip_forge_runtime import read, require, sha
from agent.hip_forge_schedule import Ledger, Limits, StopBudget
from agent.hip_skeleton_agent import OpenAICompatTransport
from analysis.hip_forge_evidence import model_request
from analysis.hip_forge_search_audit import trajectory
from scripts.hip_forge import model_check
from scripts.hip_v7_qwen_baseline import MODEL, URL


ORDER = (("real_a", "masked", "real_b"), ("masked", "real_a", "real_b"),
         ("real_a", "real_b", "masked"))


def mixed_trial(row):
    values = set(row.get("statuses", {}).values())
    return "gain" in values and bool(values - {"gain"}) and not row.get("promote")


def hardware_signal(row):
    metrics = row.get("same_graph_initial_pmc", {}).get("metrics") or {}
    return any(metrics.get(key) is not None and metrics[key] >= threshold for key, threshold in
               (("l2_read_amplification", 1.2), ("l2_write_amplification", 1.2), ("l1_stall_pct", 10.0)))


def remove_observation(payload, kind, rid):
    """Remove effects of one measured event, preserving common contract, budget and choices."""
    other = deepcopy(payload)
    g = other["groups"][rid]
    if kind == "mixed":
        recent = g["prior_attempts"][-1]
        require(recent["round"] == payload["round"]-1 and mixed_trial(recent)
                and recent["parent_id"] == payload["portfolio"] and not g.get("split_options"),
                "mask would change eligible set or parent")
        # Graph, counters and veto reasons indirectly disclose what happened. Preserve only
        # the known attempted action and its cost-independent identity, never the verdict.
        g["prior_attempts"][-1] = {k: recent[k] for k in ("round", "mechanism", "knobs", "parent_id")
                                   if k in recent}
        if "last_stall_reason" in other:
            other["last_stall_reason"][rid] = None
    elif kind == "pmc":
        require(other["round"] == 1 and hardware_signal(g), "unobserved hardware signal")
        del g["same_graph_initial_pmc"]
    else:
        raise ValueError("unknown mask")
    # In this protocol the order depends only on current times, visits and split availability.
    # No eligible case changes any of those fields. Rebuild independently before accepting.
    attention = []
    for name, group in other["groups"].items():
        details = group["details"]
        excess = sum(max(0, r["us"] * (1.0 - r["vs_torch"])) for r in details)
        attention.append({"group": name, "attempts": group["visits"], "worst": round(group["weakest"], 4),
                          "slow_shapes": sum(d["vs_torch"] < 1 for d in details),
                          "excess_us": round(excess, 4), "split_evidence": bool(group.get("split_options"))})
    attention.sort(key=lambda r: (not bool(r["slow_shapes"]), bool(r["attempts"]),
                                  not r["split_evidence"], -r["excess_us"], r["worst"]))
    require(attention == payload["attention"] and other["budget"] == payload["budget"]
            and choices(other["groups"]) == choices(payload["groups"]), "derived state leak")
    other["attention"] = attention
    return other


def select_case(out):
    """Earliest eligible mixed signal first. Otherwise the original profiled shape, or no case."""
    fallback = None
    for path in sorted(out.glob("round-*/judge-0/request.json")):
        step = path.parents[1]
        if not (step / "decision.json").exists() or (step / "judge-1").exists():
            continue
        payload = json.loads(read(path)["messages"][-1]["content"])
        for rid, group in sorted(payload["groups"].items()):
            if payload["round"] == 1 and hardware_signal(group):
                fallback = ("pmc", rid, payload, path)
            recent = group["prior_attempts"]
            if (recent and recent[-1]["round"] == payload["round"]-1 and mixed_trial(recent[-1])
                    and recent[-1]["parent_id"] == payload["portfolio"] and not group.get("split_options")):
                return "mixed", rid, payload, path
    return fallback


def classify(calls):
    if any(not calls.get(k) for k in ORDER[0]):
        return "incomplete"
    a, b, masked = (calls[k]["choice"] for k in ("real_a", "real_b", "masked"))
    if a != b:
        return "repeat_varied"
    return "changed_with_mask" if a != masked else "same_action"


def mask_hardware(payload):
    """Keep geometry, source and the legal route grammar. Remove observations and their derivatives."""
    masked = deepcopy(payload)
    for key in ("common_metrics","label_evidence","peers","recent_numeric_failures","last_stall_reason"):
        masked.pop(key,None)
    for g in masked["groups"]:
        for key in ("recent","pending_gain","retry","unblocks","events","analytical_roofline"):
            g.pop(key,None)
        profile = g["bottleneck_profile"]
        g["bottleneck_profile"] = {"shapes":[{"dims":s["dims"]} for s in profile["shapes"]]}
    return masked


def hardware_replay(out, dest, audited):
    from analysis.hip_forge_mainline import message
    ctx = read(out/"context.json")
    require(audited["eligible"] and ctx["arm"] in ("M","M2") and ctx["planner"]=="hw_bottleneck"
            and not dest.exists() and not dest.resolve().is_relative_to(out.resolve()), "ineligible replay")
    # First event-driven plan, or the opening plan if no second plan was needed.
    paths = sorted(p.parent/"judge-0/request.json" for p in out.glob("round-*/batch.json"))
    if not paths:
        return {"result":"no_qualifying_observation","requests":0}
    path = paths[min(1,len(paths)-1)]
    prompt,payload,spec = message(read(path))
    masked = mask_hardware(payload)
    profile = None
    if ctx.get("model_profile"):
        from agent.hip_forge_model import registered
        profile = registered(ctx["model_profile"])
        require(digest(vars(profile))==ctx["profile_hash"], "provider drift")
    else:
        model_check()
    budget = Ledger(Limits(1,3,192000,900,10,30,1,20),thinking=ctx["thinking"])
    transport = OpenAICompatTransport(base_url=URL,model=ctx["model"],seed=ctx["seed"],temperature=0.2,
                                     timeout_s=270,max_retries=0,thinking=ctx["thinking"],profile=profile)
    order = ORDER[ctx["index"]]
    save(dest/"branch.json",dict(path=str(path),source=sha(path),original=digest(payload),masked=digest(masked),
                                 schema=digest(spec),order=order,grammar_kept=True))
    calls,errors = {},{}
    for label in order:
        try:
            reply = invoke(transport,budget,role="judge",prompt=prompt,
                           payload=masked if label=="masked" else payload,spec=spec,folder=dest/label,
                           limit=1536,model=ctx["model"])
            validate(reply,spec)
            ordered = sorted((reply[f"rank_{g['i']}"],g["i"],g["group"],reply[f"route_{g['i']}"])
                             for g in payload["groups"])
            calls[label] = dict(choice=[[g,r] for _,_,g,r in ordered],reply=digest(reply))
        except (ModelFailure,StopBudget,ValueError) as exc:
            errors[label]=type(exc).__name__
            if budget.unknown:
                break
    require(sha(out/"result.json")==audited["source"],"changed original trajectory")
    result = dict(result=classify(calls),choices=calls,errors=errors,parent_run=audited["source"],
                  cost=budget.snapshot(),requests=budget.requests,writeback=False,formal_performance_eligible=False)
    save(dest/"summary.json",result)
    return result


def run(out: Path, dest: Path):
    audited = trajectory(out)
    ctx = read(out / "context.json")
    if ctx.get("planner")=="hw_bottleneck":
        return hardware_replay(out,dest,audited)
    require(audited["eligible"] and audited["arm"] == "M" and ctx["task_key"] in cohort()["core"],
            "only complete paired M trajectories")
    require(not dest.exists() and not dest.resolve().is_relative_to(out.resolve()), "unsafe replay directory")
    case = select_case(out)
    result = {"task": ctx["task_key"], "index": ctx["index"], "parent_run": audited["source"],
              "writeback": False, "performance_eligible": False}
    if case is None:
        result.update(result="no_qualifying_observation", requests=0, tokens=0)
        save(dest / "summary.json", result)
        return result
    kind, rid, original, path = case
    shadow = remove_observation(original, kind, rid)
    spec = judge_schema(original["groups"])
    order = ORDER[ctx["index"]]
    model_check()
    budget = Ledger(Limits(1, 3, 192000, 620, 10, 30, 1, 20))
    transport = OpenAICompatTransport(base_url=URL, model=MODEL, seed=ctx["seed"], temperature=0.2,
                                      timeout_s=180, max_retries=0)
    proposal = {"provenance": sha(path), "original": digest(original), "masked": digest(shadow),
                "schema": digest(spec), "order": order, "observed_group": rid, "kind": kind,
                "limits": asdict(budget.limits), "route": original["route"], "round": original["round"]}
    save(dest / "branch.json", proposal)
    calls = {}
    errors = {}
    for label in order:
        try:
            payload = shadow if label == "masked" else original
            answer = invoke(transport, budget, role="judge", prompt=JUDGE, payload=payload, spec=spec,
                            folder=dest / label, limit=1024, model=MODEL)
            value, _, _ = model_request(dest / label, ctx, "judge", JUDGE, spec, 1024, payload)
            validate(value, spec)
            require(value == answer and value["hypothesis"].strip() and value["falsifier"].strip(),
                    "invalid replay decision")
            calls[label] = {k: value[k] for k in ("choice", "hypothesis", "evidence_used", "falsifier")}
        except (ModelFailure, StopBudget, ValueError) as exc:
            errors[label] = type(exc).__name__
            if budget.unknown or str(exc) == "service_error":
                break
    require(sha(out / "result.json") == result["parent_run"], "replay mutated the search")
    save(dest / "decisions.json", {"calls": calls, "errors": errors, "cost": budget.snapshot()})
    result.update(kind=kind, group=rid, turn=original["round"], result=classify(calls), errors=errors,
                  branch=digest(proposal), evidence=sha(dest / "decisions.json"),
                  requests=budget.requests, tokens=budget.tokens, unknown=budget.unknown,
                  choices={k: v["choice"] for k, v in calls.items()})
    save(dest / "summary.json", result)
    return result
