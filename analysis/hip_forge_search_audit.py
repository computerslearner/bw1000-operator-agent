"""Rebuild M/K/F decision histories against actual requests, raw windows and immutable packages."""
from __future__ import annotations

from pathlib import Path
from statistics import geometric_mean

from agent.hip_forge_actions import (
    action_of, actions, code_payload, decode_proposal, implementation, materialize_action, proposal_prompt, proposal_request,
)
from agent.hip_forge_arms import build_split, fixed_prompt, planned_steps, read_step, split_pool
from agent.hip_forge_generation import digest
from agent.hip_forge_promotion import activity, inspect_unchanged, preserved
from agent.hip_forge_protocol import cohort, stem
from agent.hip_forge_roles import (
    JUDGE, choices, duplicate_rejection, judge_payload, judge_schema, proposal_identity, repair_binding, verify_binding,
)
from agent.hip_forge_runtime import read, require, restore, sha
from agent.hip_forge_schedule import STALLED_STOP, Ledger, Limits, selection, stop_reason
from agent.hip_forge_search import protection, summarize
from analysis.hip_forge_evidence import (
    call_times, device, environment, execution, model_request, origin, raw_timings, receipt, verify_measurement,
)
from analysis.hip_forge_mechanism import difference
from optimization.candidates import CandidateStore
from optimization.hip_forge_gates import LABELS, replay
from optimization.hip_forge_profile import attach
from optimization.hip_geometry_routing import affected, decide, graph_map, verify_routes
from optimization.hip_v7_preflight import preflight_hip_variant_v7
from optimization.hip_geometry_routing import group_shapes
from optimization.shape_registry import task_shapes
from runner.contract import ROOT
from scripts.hip_v7_qwen_baseline import CPU


def verify_pair(folder, a, b, targets, placement, seen):
    device(folder / "device-selection.json", placement)
    require(read(folder / "pair.json") == {"left": a, "right": b, "ids": sorted(targets),
            "pci": placement["pci"], "cpu": CPU[placement["card"]]}, "unbound comparison")
    data = replay(folder)
    for label in LABELS:
        item = read(folder / (label + ".json"))
        report = Path(item["report"]["path"])
        require(report.resolve().is_relative_to(ROOT / "reports/comparisons")
                and item["run_id"] not in seen, "duplicate or foreign timing")
        raw_timings(read(report), report.parent)
        seen.add(item["run_id"])
    return data


def charge_step(step, budget, state, prior, *, shape_count=10):
    calls = [read(p) for p in step.rglob("request-state.json")]
    frontier = dict(prior)
    frontier["requests"] += len(calls)
    frontier["tokens"] += sum(x["prompt_tokens"] + x["completion_tokens"] for x in calls)
    frontier["builds"] += shape_count * len(list(step.rglob("eval_receipt.json")))
    for file in step.rglob("pair.json"):
        cost = len(read(file)["ids"]) * sum((file.parent / (k + ".json")).exists() for k in LABELS)
        frontier["shape_windows"] += cost
        frontier["builds"] += 2 * cost
    for key in frontier:
        require(frontier[key] == budget[key] <= state[key], "incorrect " + key + " ledger")
    return frontier


def expected_offer(port, b, history, offered, limits, prior, profile, arm, anchor):
    frozen = offered["budget"]
    require(frozen["limits"] == limits and all(frozen[k] == v for k, v in prior.items())
            and not frozen["unknown_usage"] and 0 <= frozen["rechecks"] <= 2,
            "unearned budget or inconsistent limits")
    ledger = Ledger(Limits(**limits), clock=lambda: frozen["elapsed"], start_time=0, shape_count=len(anchor["wall"]))
    for name in (*prior.keys(), "rechecks"):
        setattr(ledger, name, frozen[name])
    pool = split_pool(port, b, history)
    permitted = actions(port, arm, splits=pool)
    calculated = selection(port, b, history, ledger, permitted, dual=b["candidate_id"] != anchor["candidate_id"])
    attach(calculated, profile, b)
    for rid, options in pool.items():
        if rid in calculated["groups"] and any(m.startswith("split/") for m in calculated["groups"][rid]["mechanisms"]):
            calculated["groups"][rid]["split_options"] = options
    require(digest(calculated) == digest(offered), "foreign eligibility or stale profile")
    return calculated


def verify_schedule(out, run, initial, offer, payload, states):
    ctx = run["context"]
    planned = out / "fixed-plan.json"
    limit = run["limits"]["rounds"]
    raw, _, state = model_request(out / "planner", ctx, "fixed_judge", fixed_prompt(limit),
                                  planned_steps(offer["groups"], limit), 4096, payload)
    states.append(state)
    if raw is None:
        require(not planned.exists(), "truncated plan was installed")
        return None
    data = read(planned)
    stamp = digest(data)
    require(data["anchor"] == initial["candidate_id"] and data["context"] == ctx
            and data["input"] == digest(payload) and len(data["steps"]) == run["limits"]["rounds"]
            and all(planned.stat().st_mtime_ns < p.stat().st_mtime_ns
                    for p in out.glob("round-*/code-*/request.json"))
            and not list(out.glob("round-*/judge-*")), "mutable or late F plan")
    for i, item in enumerate(data["steps"], 1):
        require(raw[f"step_{i:02d}"] == item["choice"] and raw[f"hypothesis_{i:02d}"] == item["hypothesis"]
                and item["falsifier"] == "No reproducible full-call gain with preserved correctness and protected shapes.",
                "fixed step was substituted")
    return stamp


def verify_code(step, ctx, port, locked, group, decision, record, recent, tag, states, *, history=()):
    attempt_log = record.get("attempts", [])
    previous = trial = None
    rejected = []
    corrected_duplicate = False
    known = 0
    files = sorted(step.glob("code-*/request-state.json"))
    require(len(files) <= 3, "repair cap exceeded")
    for i, file in enumerate(files):
        folder = step / f"code-{i}"
        require(file.parent == folder, "missing earlier attempt")
        token = repair_binding(locked, previous, i)[:20] if i else tag[:20]
        action = record["action"]
        spec, options = proposal_request(ctx["task_key"], locked["mechanism"], token, rejected)
        body = code_payload(port, locked, group, decision, recent, failure=previous, options=options,
                            history=history)
        body.update(ticket=token, repairs_remaining=2-i)
        role = "debugger" if i else "coder"
        response, _, state = model_request(
            folder, ctx, role, proposal_prompt(action, repair=i > 0), spec,
            {"custom_hip_patch": 4096, "slot_patch": 2048}.get(action, 1024), body)
        states.append(state)
        if response is None:
            require(i == len(files)-1 and not record["promote"], "truncated code accepted")
            continue
        a = attempt_log[i]
        known += 1
        require(response["ticket"] == a["ticket"] == token and digest(response) == a["response"]
                and response["action"] == action and a["role"] == role, "stale code response")
        decoded = decode_proposal(response, options)
        actual = implementation(decoded)
        proposal = proposal_identity(locked, actual)
        require(a["proposal"] == proposal, "wrong proposal fingerprint")
        duplicate = duplicate_rejection(locked, response, proposal, body["tried_knobs_by_target"][record["target"]])
        if duplicate:
            require(a.get("stage") == duplicate["stage"] and "source" not in a and "knobs" not in a
                    and not (folder / "variant.json").exists() and not (folder / "challenge").exists()
                    and read(folder / "rejection.json") == duplicate, "duplicate reached compilation or drifted")
            if ctx["arm"] == "F" or corrected_duplicate or i == 2:
                reasons = [duplicate["stage"]] + (["scheduled_skip"] if ctx["arm"] == "F" else [])
                require(i == len(files)-1 and not record["promote"] and record["reasons"] == reasons,
                        "duplicate correction exceeded or fixed step substituted")
            else:
                require(i < len(files)-1 or any(x.startswith(("model:", "budget:")) for x in record.get("reasons", [])),
                        "duplicate correction missing")
                corrected_duplicate = True
                previous = duplicate
                rejected.append(actual)
            continue
        require(a.get("stage") != "precheck_duplicate_knobs", "false duplicate")
        if actual in rejected:
            stage = "gate0_repeated_failure"
            require(i == len(files)-1 and a["stage"] == stage and not record["promote"] and
                    record["reasons"] == ["repeated_repair", stage] and "source" not in a and
                    not (folder / "variant.json").exists() and not (folder / "challenge").exists()
                    and read(folder / "rejection.json") == {"stage": stage, "binding": tag,
                         "response": response, "previous_attempt": rejected.index(actual)},
                    "repeated repair reached evaluation or its evidence changed")
            continue
        require(a.get("stage") != "gate0_repeated_failure", "unexpected early rejection")
        v = None
        try:
            v, knobs = materialize_action(port, locked, decoded, tag=token, arm=ctx["arm"], attempt=i)
        except (ValueError, TypeError, OverflowError):
            require(a.get("stage") == "gate0_materialize" and not (folder / "variant.json").exists(),
                    "materialization changed")
        if v is not None:
            require(digest(v.to_dict()) == digest(read(folder / "variant.json"))
                    and v.source_sha256 == a["source"] and digest(knobs) == digest(a["knobs"]),
                    "model proposal differs from compiled source")
            gate = preflight_hip_variant_v7(port.abi, v, group_shapes(port)[record["target"]],
                                            custom_splits=port.custom_splits)
            require(gate.passed == (a.get("stage") != "gate0_preflight"), "preflight drift")
        if "stage" in a:
            rejected.append(actual)
            previous = read(folder / "rejection.json")
            require(previous["binding"] == tag and previous["response"] == response
                    and previous["stage"] == a["stage"] and previous["prior_source"] == (v.hip_source if v else None)
                    and previous["candidate"] == digest({k: x for k, x in a.items() if k != "stage"}),
                    "unbound failure")
            if a["stage"].startswith(("gate1", "gate2")):
                ref = read(folder / "challenge/trial/eval_receipt.json")
                report = read(ref["report_path"])
                require(sha(ref["report_path"]) == ref["report_sha256"]
                        and report["status"] == ref["status"] != "provisional_pass"
                        and report["device"]["pci_bus_id"] == ctx["pci"]
                        and report["source_candidate_id"] == ref["candidate_id"]
                        and report["task_key"] == ctx["task_key"], "unverified failure")
        else:
            require(i == len(files)-1 and v is not None, "unjustified repair")
            trial = port.with_variant(v)
    require(known == len(attempt_log), "extra or missing repair")
    reasons = record.get("reasons", [])
    if "precheck_duplicate_knobs" in reasons:
        require(known and attempt_log[-1].get("stage") == "precheck_duplicate_knobs", "invented duplicate stall")
    if "repeated_repair" in reasons:
        require(known and attempt_log[-1].get("stage") == "gate0_repeated_failure", "invented repair stall")
    if "repair_exhausted" in record.get("reasons", []):
        require(known == 3 and trial is None and previous and record["reasons"] == [
            "repair_exhausted", previous["stage"]], "unverified exhaustion")
    return trial


def verify_challenge(folder, port, b, trial, history, item, anchor, placement, seen):
    record = read(folder / "outcome.json")
    ids = affected(port, trial, task_shapes(port.task_key))
    require(record["parent_id"] == b["candidate_id"] and record["affected"] == sorted(ids)
            and all(item[k] == v for k, v in summarize(record).items()), "challenge summary drift")
    if "candidate" not in record:
        require(not ids and record["reasons"] == ["unchanged_route"], "unverified candidate")
        return None
    c = record["candidate"]
    raw = verify_measurement(c, trial, previous=read(b["report"]))
    graphs = verify_routes(trial, raw)
    parent = verify_routes(port, read(b["report"]))
    key = activity(graphs, ids)
    require(key == record["graph_key"] and activity(parent, ids) == record["parent_graph_key"],
            "execution identity drift")
    rid = item["target"] if item["action"] != "split" else item["split_evidence"]["rule"]["child_regime"]
    previous = next((r.get("knobs") for r in reversed(history) if r.get("target") == rid
                     and r.get("promote") and r.get("action") == "instantiate_skeleton"), None)
    facts, diff = difference(port, trial, left=b, right=c, rid=rid,
                             action=item["action"], before=previous, after=item["knobs"])
    require(read(folder / "mechanism.json") == {"facts": facts, "diff": diff}
            and item["category"] == facts["category"], "execution classification drift")
    if key in {record["parent_graph_key"], *(r.get("graph_key") for r in history)}:
        require(record["reasons"] == ["duplicate_device_code"] and not item["promote"], "duplicate promoted")
        return facts
    if any(graphs[s]["graph_sha256"] != parent[s]["graph_sha256"] for s in set(graphs)-ids):
        require(record["reasons"] == ["cross_branch_graph_drift"] and not item["promote"], "unintended change")
        return facts
    blocked = protection(anchor, history)
    early = inspect_unchanged(b, c, set(graphs)-ids, protected=blocked)
    target = folder / "targets.json"
    require(record["early_flags"] == early and read(target) == {
                "changed": sorted(ids), "early_flags": early, "source": c["report_sha256"]}
            and target.stat().st_mtime_ns <= (folder / "vs-parent/pair.json").stat().st_mtime_ns,
            "changed or late primary targets")

    def pair(name, reference, targets):
        initial = verify_pair(folder / name, reference, c, targets, placement, seen)
        if name + "_first" in record:
            statuses = {x["status"] for x in initial["shapes"].values()}
            require(record[name + "_first"] == initial and "unstable" in statuses
                    and not statuses.intersection({"loss", "unconfirmed"}), "invalid recheck")
            return verify_pair(folder / (name + "-repeat"), reference, c, targets, placement, seen)
        return initial
    left = pair("vs-parent", b, ids | set(early))
    require(left == record["parent_pair"], "changed primary measurement")
    if early and not preserved({"shapes": {sid: left["shapes"][sid] for sid in early}}, early):
        require(not item["promote"] and record["reasons"] == ["early_cross_branch_not_preserved"]
                and record["rechecks"] == int("vs-parent_first" in record)
                and record["local_gains"] == sorted(s for s in ids if left["shapes"][s]["status"] == "gain")
                and "reload" not in record and "anchor_pair" not in record, "unconfirmed branch accepted")
        return facts
    statuses = {left["shapes"][sid]["status"] for sid in ids}
    direct = b["candidate_id"] != anchor["candidate_id"] and "gain" in statuses and statuses <= {"gain", "flat"}
    right = pair("vs-anchor", anchor, ids) if direct else None
    require(right == record.get("anchor_pair"), "missing direct gate")
    def check(r):
        return decide(affected_ids=ids, parent=b, trial=r, anchor=anchor, protected=blocked,
                      versus_parent=left, versus_anchor=right)
    verdict = check(c)
    require(record["verdict"] == verdict, "promotion cannot be reproduced")
    if not verdict["promote"]:
        require(not item["promote"] and "reload" not in record, "replaced failed proposal")
        return facts
    if "reload" not in record:
        require(not item["promote"] and record["reasons"] == ["reload_failed"], "missing reload")
        return facts
    again = record["reload"]
    reloaded = verify_measurement(again, trial, previous=raw)
    require(again["candidate_id"] == c["candidate_id"] and graph_map(reloaded) == graphs,
            "trial cannot be reloaded")
    eligible = check(again)
    require(record["reload_verdict"] == eligible, "reload veto changed")
    flags = inspect_unchanged(b, again, set(graphs)-ids, protected=blocked) if eligible["promote"] else {}
    require(record.get("unchanged_flags", {}) == flags, "missing unchanged-branch alert")
    pending = set(flags) - set(early)
    traced = not pending
    if "unchanged_pair" in record:
        pair_data = verify_pair(folder / "vs-unchanged", b, again, pending, placement, seen)
        require(pair_data == record["unchanged_pair"] and pending, "unbound extra comparison")
        traced = preserved(pair_data, pending)
    require(record["rechecks"] == sum(k in record for k in
            ("vs-parent_first", "vs-anchor_first", "unchanged_pair")), "incorrect recheck cost")
    require(item["promote"] == bool(eligible["promote"] and traced), "unjustified selection")
    if item["promote"]:
        require(item["confirmed_speed"] == {k: min(c["wall"][k], again["wall"][k]) for k in ids}
                and read(folder / "confirmed.json")["snapshot_id"] == record["snapshot_id"]
                and read(folder / "confirmed.json")["receipt"] == again, "lost protected path")
    return facts


def audit_turn(out, ctx, budget, port, b, anchor, history, profile, states, previous, stamp, seen):
    arm, index = ctx["arm"], len(history) + 1
    step = out / f"round-{index:02d}"
    record = read(step / "settled.json")
    place = cohort()["tasks"][ctx["task_key"]]
    device(step / "device-selection.json", place)
    require(record["parent_id"] == b["candidate_id"] and record["round"] == index, "wrong parent or turn")
    offered = read(step / "offer.json")
    offer = expected_offer(port, b, history, offered, budget, previous, profile, arm, anchor)
    payload = judge_payload(ctx, port, b, offer, history)
    decision = None
    if arm == "F":
        if index == 1:
            stamp = verify_schedule(out, {"context": ctx, "limits": budget}, anchor, offer, payload, states)
            previous["requests"] += 1
            previous["tokens"] += states[-1]["prompt_tokens"] + states[-1]["completion_tokens"]
        if stamp:
            require(record["plan_hash"] == stamp, "different fixed plan")
            decision = read_step(out / "fixed-plan.json", stamp, ctx, index, choices(offer["groups"]))
    else:
        for i in range(2):
            path = step / f"judge-{i}"
            if not path.is_dir():
                break
            decision, _, state = model_request(path, ctx, "judge", JUDGE, judge_schema(offer["groups"]), 1024, payload)
            states.append(state)
            if (step / f"reject-{i}.json").exists():
                decision = None
    facts = None
    trial = None
    marker = None
    if not (step / "binding.json").exists():
        require(decision is None and not record["promote"] and not list(step.glob("code-*"))
                and not {"target", "mechanism", "attempts", "challenge"}.intersection(record),
                "unbound decision entered compilation")
        if arm == "F" and stamp:
            require(record["reasons"] == ["scheduled_skip"] and "target" not in record,
                    "unrecorded fixed skip")
    else:
        lock = read(step / "binding.json")
        require(read(step / "decision.json") == decision and record["mechanism"] == lock["mechanism"]
                and record["action"] == action_of(lock["mechanism"]),
                "decision substitution")
        tag = verify_binding(lock, context=ctx, current=port, receipt=b, offer=offer, decision=decision,
                             turn=index, target=record["target"])
        if record["action"] == "split":
            trial, key, option = build_split(port, b, lock, history, arm=arm)
            require(key == record["split_key"] and option == record["split_evidence"], "stale split")
            challenge = step / "split"
        else:
            rid = record["target"]
            trial = verify_code(step, ctx, port, lock, offer["groups"][rid], decision, record,
                                payload["groups"][rid]["prior_attempts"], tag, states, history=history)
            challenge = step / ("code-" + str(len(record["attempts"])-1)) / "challenge"
        if "challenge" in record:
            require(trial and str(challenge) == record["challenge"], "wrong candidate location")
            facts = verify_challenge(challenge, port, b, trial, history, record, anchor, place, seen)
            if record["promote"]:
                marker = challenge / "confirmed.json"
        else:
            require(not record["promote"] and not record.get("statuses") and not record.get("graph_key")
                    and not {"duplicate_device_code", "unchanged_route"}.intersection(record.get("reasons", [])),
                    "promotion or graph verdict without validation")
    if index == 8 and (out / "prefix-08/eval_receipt.json").exists():
        previous["builds"] += len(anchor["wall"])
    updated = charge_step(step, record["budget"], budget, previous, shape_count=len(anchor["wall"]))
    return record, updated, stamp, marker, facts


def trial_evidence(step, task, pci, fact, *, shape_count=10):
    """A submitted proposal may be a no-op, and a split can require a build without asking Coder."""
    trials = list(step.glob("code-*/challenge/trial/eval_receipt.json"))
    split = step / "split/trial/eval_receipt.json"
    if split.exists():
        require(not trials, "split also submitted code")
        trials = [split]
    compiled, correct = 0, []
    for path in trials:
        ticket = read(path)
        raw = read(ticket["report_path"])
        require(sha(ticket["report_path"]) == ticket["report_sha256"]
                and raw["task_key"] == task and raw["device"]["pci_bus_id"] == pci
                and raw["source_candidate_id"] == ticket["candidate_id"] and raw["status"] == ticket["status"],
                "unbound trial evaluation")
        if raw["compile"]["status"] == "passed":
            builds = raw["compile"]["shapes"]
            require(len(builds) == shape_count and all(b["status"] == "passed" and b["launch_backend"] == "prepared"
                                              for b in builds), "partial trial build")
            compiled += 1
        if raw["status"] == "provisional_pass":
            require(raw["compile"]["status"] == "passed", "pass without build")
            correct.append(ticket["candidate_id"])
    require(correct == ([fact["child"]] if fact else []), "unaccounted trial")
    return {"submitted": len(trials), "compiled_trials": compiled, "compiled": bool(compiled),
            "correct": bool(correct)}


def stall_counts(offers, history, stop):
    """Count new restrictions once, including the unused terminal offer. Count every charged precheck hit."""
    last = set()
    activations = 0
    for offer in offers:
        active = {(rid, item) for rid, reasons in offer["stall_cooldowns"].items() for item in reasons}
        activations += len(active - last)
        last = active
    hits = sum(a.get("stage") == "precheck_duplicate_knobs" for r in history for a in r.get("attempts", []))
    return {"stall_cooldowns": activations, "precheck_duplicate_knobs": hits, "early_stop_stalled": stop == STALLED_STOP}


def trajectory(out, *, partial=False):
    """Allow a settled prefix for engineering diagnostics, never count it in the final panel."""
    complete = not partial and (out / "result.json").is_file()
    require(complete or partial, "incomplete trajectory")
    ctx = read(out / "context.json")
    arm, task = ctx["arm"], ctx["task_key"]
    if ctx.get("planner") == "hw_bottleneck" and arm in ("M","K","F","S"):
        from analysis.hip_forge_mainline import audit
        if partial:
            return dict(partial=True,arm=arm,task=task,index=ctx["index"],
                        settled=len(list(out.glob("round-*/settled.json"))),eligible=False)
        return audit(out)
    from_dir = out.parent / (stem(task, ctx["index"]) + "origin")
    initial = origin(from_dir)
    placement = cohort()["tasks"][task]
    plan = read(out / "request-plan.json")
    limits = plan["allowances"]["search"]
    prov = read(out / "provenance.json")
    require(prov["identical_deployment"] and not prov["pilot"] and prov["origin"] == initial["origin"]
            and prov["snapshot_id"] == initial["snapshot"] and prov["path"] == str(from_dir)
            and prov["source_hash"] == sha(from_dir / (initial["origin"] + ".json")), "changed shared start")
    state = CandidateStore()
    marker = out / "start.json"
    port, b = restore(marker, state, context=ctx, allow_assisted=initial["origin"] == "B")
    common = read(from_dir / "origin.json")
    require(b == common["initial_receipt"] and ctx["seed"] == read(from_dir / "context.json")["seed"],
            "independent arm changed starting point")
    if complete:
        run, _ = execution(out, arm=arm)
        final = run["initial"]
        if initial["origin"] == "B":
            require(not final["eligible"] and final["receipt"] == b and not list(out.glob("round-*")),
                    "assisted arm misclassified")
            return {**receipt(out, run, []), "eligible": False, "origin": "B", "wall": b["wall"],
                    "candidate": b["candidate_id"], "environment": environment(b),
                    "full_call_us": initial["full_call_us"]}
        require(not final["controlled"] and not final["pilot"] and final["origin"] == "C0"
                and final["arm"] == arm and final["baseline"] == b and run["usage"] == final["ledger"],
                "altered panel identity")
    anchor = b
    history, states, facts, seen, offers = [], [], [], set(), []
    paid = {k: 0 for k in ("requests", "tokens", "shape_windows", "builds")}
    count = len(list(out.glob("round-*/settled.json")))
    require(count <= limits["rounds"], "excess rounds")
    stamp = prefix = None
    for n in range(1, count+1):
        item, paid, stamp, new, change = audit_turn(out, ctx, limits, port, b, anchor, history,
                                                  common["profile"], states, paid, stamp, seen)
        marker = new or marker
        require(str(marker) == item["checkpoint"], "unconfirmed checkpoint")
        port, b = restore(marker, state, context=ctx)
        require(b["candidate_id"] == item["selected"] and item["promote"] == (item["selected"] != item["parent_id"]),
                "non-atomic change or missing rollback")
        history.append(item)
        offers.append(read(out / f"round-{n:02d}/offer.json"))
        facts.append(change)
        if n == 8 and (out / "prefix-08/verified.json").is_file():
            prefix = read(out / "prefix-08/verified.json")
            raw = verify_measurement(prefix, port, previous=read(b["report"]))
            require(prefix["candidate_id"] == b["candidate_id"] and graph_map(raw) == graph_map(read(b["report"])),
                    "eighth round selection changed")
    if not complete:
        return dict(partial=True, arm=arm, task=task, index=ctx["index"], settled=count,
                    promotions=sum(r["promote"] for r in history), windows=len(seen), paid=paid,
                    **stall_counts(offers, history, None))
    if final["stop"] in (STALLED_STOP, "no_eligible_group"):
        step = out / f"round-{count+1:02d}"
        device(step / "device-selection.json", placement)
        empty = expected_offer(port, b, history, read(step / "offer.json"), limits, paid,
                               common["profile"], arm, anchor)
        require(count < limits["rounds"] and not empty["groups"] and stop_reason(empty["blocked"]) == final["stop"]
                and not list(step.rglob("request-state.json")) and not (step / "binding.json").exists(),
                "incorrect early stop or extra attempt")
        offers.append(empty)
    require(len(offers) == len(list(out.glob("round-*/offer.json"))), "unexpected stop evidence")
    require(final["selected"] == str(marker) and final["rounds"] == history and final["prefix"] == prefix
            and final["plan_hash"] == stamp and final["final"] == read(out / "final/verified.json")
            and (final["stop"] != "round_limit" or count == limits["rounds"]), "final trajectory drift")
    last = final["final"]
    raw = verify_measurement(last, port, previous=read(b["report"]))
    graphs = graph_map(raw)
    require(graphs == graph_map(read(b["report"])) and last["candidate_id"] == b["candidate_id"],
            "final executable changed")
    base_graphs = graph_map(read(anchor["report"]))
    changed = sorted(k for k in graphs if graphs[k]["code_and_launch_sha256"] !=
                     base_graphs[k]["code_and_launch_sha256"])
    guard = read(out / "final-guard.json")
    flags = inspect_unchanged(anchor, last, changed, protected=protection(anchor, history))
    require(guard == final["terminal"] and guard["flags"] == flags and guard["changed"] == changed,
            "changed final alerts")
    if flags and "pair" in guard:
        check = verify_pair(out / "final-vs-origin", anchor, last, flags, placement, seen)
        require(check == guard["pair"], "terminal evidence drift")
        allowed = preserved(check, flags)
    else:
        allowed = not flags
    require(allowed == final["release"] == guard["state"].startswith("verified"), "wrong release permission")
    usage = charge_step(out, run["usage"], limits, {k: 0 for k in paid}, shape_count=len(anchor["wall"]))
    rechecks = sum(x.get("rechecks", 0) for x in history) + int("pair" in guard)
    require(rechecks == final["ledger"]["rechecks"] <= 2 and len(seen) ==
            len(list(out.rglob("five_windows.json"))) * 5, "unaccounted measurement")
    rows = []
    for item, fact in zip(history, facts):
        row = {k: item[k] for k in ("round", "action", "mechanism", "category", "promote", "target", "reasons",
                                      "statuses", "local_gains", "elapsed", "graph_key", "selected", "rechecks",
                                      "parent_id") if k in item}
        row["attempts"] = len(item.get("attempts", []))
        row["precheck_duplicate_knobs"] = sum(a.get("stage") == "precheck_duplicate_knobs"
                                               for a in item.get("attempts", []))
        step = out / f"round-{item['round']:02d}"
        row.update(trial_evidence(step, task, ctx["pci"], fact, shape_count=len(anchor["wall"])))
        row["retained"] = []
        if fact:
            row.update(diff=fact["source_diff"], executed=fact["executed_shapes"],
                       review=fact["eligible_for_review"])
            if item["promote"]:
                row["retained"] = sorted(k for k, v in fact["changes"].items()
                                          if graphs[k]["graph_sha256"] == v["after"])
        rows.append(row)
    return {**receipt(out, run, states), **stall_counts(offers, history, final["stop"]),
            "eligible": True, "origin": "C0", "plan": stamp,
            "anchor": anchor["candidate_id"], "initial": anchor["report_sha256"],
            "candidate": last["candidate_id"], "report": last["report_sha256"],
            "profile_hash": initial["profile_hash"], "prefix": prefix["wall"] if prefix else None,
            "wall": last["wall"], "geomean": geometric_mean(last["wall"].values()),
            "terminal": guard["state"], "release": allowed, "stop": final["stop"],
            "rounds": rows, "windows": len(seen), "cost": usage, "rechecks": rechecks,
            "prefix_us": call_times(read(prefix["report"])) if prefix else None,
            "full_call_us": call_times(raw), "environment": environment(last)}
