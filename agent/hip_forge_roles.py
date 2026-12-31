"""Q06a. Build each request from one live decision and reject stale handoffs."""
from __future__ import annotations

import json
from pathlib import Path
import time

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import read, require, sha
from agent.hip_forge_schedule import StopBudget, stall_reason
from agent.hip_skeleton_agent import validate_xgrammar_schema
from optimization.hip_geometry_routing import group_shapes, variant_for

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
JUDGE = (
    "You are the Judge for one gfx936 HIP optimization round. Select one exact choice from "
    "the available group::mechanism pairs. Each choice binds the evidence of that group only. "
    "Use measured full-call wall time, worst shape, coverage, recent mixed results, cost and "
    "hardware facts. Inspect the attention list before deciding. A ratio below 1 means slower than "
    "PyTorch. Target untried slow groups first, especially large positive excess_us. Do not spend "
    "early rounds on fast shapes when slow calls dominate. Where prior attempts failed, distinguish "
    "numerical failures, device-equivalent proposals and timing variability. Adapt the mechanism "
    "to the failure. Do not repeat any tried_knobs_by_target entry. Use last_stall_reason to "
    "change the hypothesis without treating a duplicate or failed repair as timing evidence. "
    "Then consider unexplored groups and "
    "actionable bottlenecks. Explain one alternative and why it waits. Propose a falsifiable "
    "implementation hypothesis, its scope and a stopping test. Do not assume a fixed schedule. "
    "Logical bandwidth and compute estimates are not measured hardware counters. Never invent "
    "profiles or change the math. You cannot approve promotion. At most 25 words per text field."
)


def enum(values):
    values = list(values)
    require(values and len(set(values)) == len(values), "empty or duplicate menu")
    return {"type": "string", "enum": values}


def schema(props):
    spec = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    require(not validate_xgrammar_schema(spec), "bad model schema")
    return spec


def validate(record, spec):
    props = spec["properties"]
    require(isinstance(record, dict) and record.keys() == props.keys(), "missing or extra response fields")
    for key, sub in props.items():
        value = record[key]
        require(type(value) is {"integer": int, "string": str}[sub["type"]], f"wrong type for {key}")
        require("enum" not in sub or value in sub["enum"], f"out of range: {key}")
    return record


class ModelFailure(RuntimeError):
    """A charged transport or decoding error is never a kernel repair opportunity."""


def invoke(transport, ledger, *, role, prompt, payload, spec, folder: Path, limit, model):
    # Upper bound for byte fallback tokenization of the user and system parts.
    size = len(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()) + len(prompt.encode())
    if size + limit + 512 > 64000:
        raise StopBudget("context_limit")
    ledger.ensure(requests=1, tokens=size + limit + 512)
    ledger.requests += 1
    before = time.monotonic()
    response = None
    try:
        response = transport.invoke(role=role, system_prompt=prompt, user_payload=payload, schema=spec,
                                    receipt_dir=folder, max_tokens=limit)
    except (OSError, TimeoutError, RuntimeError, KeyError, IndexError, TypeError, ValueError) as exc:
        category = ("truncated" if "truncated" in str(exc) else
                    "service_error" if isinstance(exc, (OSError, RuntimeError)) else "malformed_response")
        raise ModelFailure(category) from exc
    finally:
        state_path = folder / "request-state.json"
        state = read(state_path) if state_path.is_file() else {}
        p, c = state.get("prompt_tokens"), state.get("completion_tokens")
        if type(p) is int and type(c) is int and p > 0 and c > 0:
            ledger.tokens += p + c
        else:
            ledger.unknown = True
        save(folder / "call.json", {"role": role, "payload": digest(payload), "schema": digest(spec),
                                    "prompt": digest(prompt), "seconds": time.monotonic() - before,
                                    "ledger": ledger.snapshot()})
    ledger.ensure()
    raw = read(folder / "response.json")
    require(raw["model"] == state["model"] == model and state["status"] == "complete"
            and state["request_sha256"] == sha(folder / "request.json")
            and state["response_sha256"] == sha(folder / "response.json")
            and raw["choices"][0]["finish_reason"] == "stop", "incomplete model receipt")
    try:
        return validate(response.parsed, spec)
    except ValueError as exc:
        raise ModelFailure("invalid_schema") from exc


def choices(groups):
    return [f"{rid}::{mech}" for rid, group in sorted(groups.items()) for mech in group["mechanisms"]]


def judge_schema(groups):
    return schema({"choice": enum(choices(groups)), "hypothesis": STRING, "evidence_used": STRING,
                   "scope": STRING, "falsifier": STRING, "alternative": STRING})


def proposal_identity(locked, actual):
    """Use decoded knobs, exact body and launch, or a replacement on its actual slot parent."""
    scope = {"task": locked["context"]["task_key"], "target": locked["regime"],
             "version": locked["regime_version"], "mechanism": locked["mechanism"]}
    if actual["action"] == "slot_patch":
        scope["slot_parent"] = locked["source"]
    item = {"fingerprint": digest([scope, actual]), "version": scope["version"]}
    if actual["action"] == "instantiate_skeleton":
        item["knobs"] = {k: v for k, v in actual.items() if k != "action"}
    if "slot_parent" in scope:
        item["slot_parent"] = scope["slot_parent"]
    return item


def proposal_memory(current, history, targets):
    """One arm only. Record the first charged attempt, never expose historical kernel text."""
    rows = group_shapes(current)
    tried, last = {}, {}
    for rid in targets:
        version = digest({"rows": rows[rid], "splits": current.custom_splits})
        entries = {}
        last[rid] = None
        for r in history:
            if r.get("target") != rid:
                continue
            last[rid] = stall_reason(r)
            for i, attempt in enumerate(r.get("attempts", [])):
                item = attempt.get("proposal")
                if not item or item["version"] != version:
                    continue
                if "slot_parent" in item and item["slot_parent"] != variant_for(current, rid).source_sha256:
                    continue
                key = item["fingerprint"]
                entries.setdefault(key, {"round": r["round"], "attempt": i, "mechanism": r["mechanism"],
                                         **{k: item[k] for k in ("fingerprint", "knobs") if k in item}})
        tried[rid] = list(entries.values())
    return {"tried_knobs_by_target": tried, "last_stall_reason": last}


def duplicate_rejection(locked, reply, proposal, tried):
    prior = next((r for r in tried if r["fingerprint"] == proposal["fingerprint"]), None)
    if prior is None:
        return None
    return {"stage": "precheck_duplicate_knobs", "binding": digest(locked), "response": reply,
            "previous_round": prior["round"], "previous_attempt": prior["attempt"],
            "fingerprint": prior["fingerprint"],
            "diagnostic": "Already submitted for this group. Choose an untried implementation "
                          "within the locked mechanism. Another duplicate ends this turn."}


def judge_payload(context, current, receipt, selection, history):
    option_groups = {}
    for rid, group in selection["groups"].items():
        previous = [e for e in history if e.get("target") == rid][-3:]
        recent = [prior_summary(e) for e in previous]
        option_groups[rid] = {**group, "prior_attempts": recent}
    attention = []
    for name, group in option_groups.items():
        details = group["details"]
        excess = sum(max(0, d["us"] * (1.0 - d["vs_torch"])) for d in details)
        attention.append({"group": name, "slow_shapes": sum(d["vs_torch"] < 1 for d in details),
                          "excess_us": round(excess, 4), "worst": round(group["weakest"], 4),
                          "attempts": group["visits"], "split_evidence": bool(group.get("split_options"))})
    attention.sort(key=lambda r: (not bool(r["slow_shapes"]), bool(r["attempts"]),
                                  not r["split_evidence"], -r["excess_us"], r["worst"]))
    return {**proposal_memory(current, history, option_groups),
            "attention": attention, "context": context, "round": len(history) + 1, "remaining": selection["remaining"],
            "portfolio": receipt["candidate_id"], "route": selection["route"],
            "contract": {"axes": list(current.abi.axes), "precision": list(current.abi.precision_rules)},
            "device": {"arch": "gfx936", "wave": 64, "CUs": 80, "LDS_bytes": 65536},
            "groups": option_groups, "budget": selection["budget"],
            "units": "us=full call median; vs_torch=PyTorch time / HIP time; "
                     "logical_GB_s=minimum tensor bytes / us / 1000; prior attempts carry original parents."}


def prior_summary(entry):
    """Surface the failed legal choices, without transferring code or the old hypothesis."""
    fields = ("round", "mechanism", "statuses", "timing", "knobs", "reasons", "promote",
              "isa_delta", "parent_id", "graph_key")
    info = {k: entry[k] for k in fields if k in entry}
    failures = [{k: log[k] for k in ("stage", "knobs") if k in log}
                for log in entry.get("attempts", []) if "stage" in log]
    if failures:
        info["rejected_configurations"] = failures
    return info


def target_of(choice):
    parts = choice.split("::")
    require(len(parts) == 2 and all(parts), "invalid decision")
    return parts


def assert_target(requested, selected):
    require(requested == selected, "stale target: cannot pair a redirected group with the prior hypothesis")


def binding(context, current, receipt, offer, decision, *, turn, target=None):
    rid, mechanism = target_of(decision["choice"])
    assert_target(rid, rid if target is None else target)
    require(decision["choice"] in choices(offer["groups"]) and decision["hypothesis"].strip()
            and decision["falsifier"].strip(), "inactive target or missing hypothesis")
    require(context["task_key"] == current.task_key and context["task_hash"] == current.task_hash
            and context["pci"] == receipt["pci"] and offer["route"] == digest(current.to_summary_dict()),
            "stale contract or route")
    rows = group_shapes(current)[rid]
    group = offer["groups"][rid]
    var = variant_for(current, rid)
    require(group["evidence"] == digest({"parent": receipt["candidate_id"], "source": var.source_sha256,
            "report": receipt["report_sha256"], "group": rid, "details": group["details"]}),
            "foreign evidence")
    return {"context": context, "round": turn, "regime": rid, "mechanism": mechanism,
            "regime_version": digest({"rows": rows, "splits": current.custom_splits}),
            "parent_bundle": receipt["candidate_id"], "source": var.source_sha256,
            "route": offer["route"], "report": receipt["report_sha256"],
            "input": receipt["input_hash"], "environment": receipt["environment_id"],
            "hypothesis": digest(decision), "evidence": group["evidence"],
            "budget": digest(offer["budget"]), "offer": digest(offer)}


def verify_binding(locked, **kwargs):
    require(digest(binding(**kwargs)) == digest(locked), "stale handoff")
    return digest(locked)


def repair_binding(locked, failure, count):
    require(1 <= count <= 2 and (failure["stage"].startswith(("gate0", "gate1", "gate2"))
            or failure["stage"] == "precheck_duplicate_knobs")
            and failure["binding"] == digest(locked) and failure["response"] and failure["diagnostic"],
            "unauthorized repair")
    return digest({"round_binding": locked, "failure": failure, "repair_count": count})


def replay_redirects(base, tasks):
    """Read archived developer-set decisions only. Never pass this evidence to a new campaign."""
    from scripts.hip_v7_qwen_baseline import prior_folders
    rejected = []
    for task, directory in prior_folders(base / "results/formal_runs/qwen38_prior", tasks).items():
        for step in read(directory / "trajectory.json")["rounds"]:
            if not step.get("cooldown_redirect"):
                continue
            request = directory / f"round-{step['round']}/coder/request.json"
            payload = json.loads(read(request)["messages"][-1]["content"])
            judge = step["judge"]
            require(payload["task_key"] == task and payload["hypothesis"] == judge["hypothesis"]
                    and payload["regime_id"] == step["regime_id"], "unexpected archived redirect")
            try:
                assert_target(judge["target_regime_id"], payload["regime_id"])
            except ValueError:
                rejected.append({"task": task, "round": step["round"], "request_hash": sha(request)})
    require(len(rejected) == 11, "archived handoff regression")
    return rejected
