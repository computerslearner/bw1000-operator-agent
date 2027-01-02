"""Run feedback-driven HIP-Forge rounds against a locked, tested starting point."""
from __future__ import annotations

import ast
import json
from itertools import product
import math
import time

from agent.hip_forge_actions import (
    action_of, actions, code_payload, decode_proposal, implementation, materialize_action,
    proposal_prompt, proposal_request, proposal_schema,
)
from agent.hip_forge_generation import digest, save, _public
from agent.hip_forge_local import PREFIX, local_variant, loop_slots, same_code
from agent import hip_forge_routes as routes
from agent.hip_forge_arms import build_split, freeze_plan, read_step, split_pool
from analysis.hip_forge_mechanism import difference
from agent.hip_forge_promotion import challenge, checked_subset, inspect_unchanged, preserved
from agent.hip_forge_roles import (
    HW_CODE, HW_PLAN, JUDGE, ModelFailure, _slot_text, bind_edits, binding, choices, duplicate_rejection, hw_coder_payload,
    hw_plan_payload, hw_write_feedback, invoke, judge_payload, judge_schema,
    M2_PLAN, m2_coder_payload, m2_plan_payload, m2_schema, m2_steps, proposal_identity, proposal_memory, repair_binding,
    target_of, validate, verify_binding,
)
from agent.hip_forge_runtime import evaluate, read, require, restore, shared_start, snapshot
from agent.hip_forge_schedule import (
    Ledger, Limits, StopBudget, control_due, hw_groups, m2_groups, parameter_misses, selection, stop_reason,
)
from agent.hip_skeleton_agent import GateOutcome, materialize_candidate_variant
from optimization.hip_forge_gates import admit, measure, replay
from optimization.hip_forge_profile import attach
from optimization.hip_geometry_routing import group_shapes, variant_for, verify_routes
from optimization.hip_v7_preflight import preflight_hip_variant_v7


def summarize(outcome):
    rows = {sid: row for sid, row in outcome.get("parent_pair", {}).get("shapes", {}).items()
            if sid in outcome["affected"]}
    return {"graph_key": outcome.get("graph_key"), "statuses": {s: r["status"] for s, r in rows.items()},
            "timing": {s: {k: round(r[k], 5) for k in ("median", "max_iqr", "aa_drift") if k in r}
                       for s, r in rows.items()}, "promote": outcome["promote"], "reasons": outcome["reasons"],
            "local_gains": outcome["local_gains"], "rechecks": outcome["rechecks"],
            **({"c0_separation": outcome["c0_separation"]} if "c0_separation" in outcome else {})}


def protection(anchor, history):
    """Keep each previously earned threshold across unrelated portfolio launches."""
    protected = dict(anchor["wall"])
    for item in history:
        if item.get("promote"):
            for sid, speed in item["confirmed_speed"].items():
                protected[sid] = max(protected[sid], speed)
    return protected


def final_guard(engine, out, current, anchor, final, history, budget):
    """Assess final allocation and dispatch on the changed code paths, with no score selection."""
    from optimization.hip_geometry_routing import graph_map
    before = graph_map(read(anchor["report"]))
    last = verify_routes(current, read(final["report"]))
    changed = sorted(k for k in before if before[k]["code_and_launch_sha256"]
                     != last[k]["code_and_launch_sha256"])
    flags = inspect_unchanged(anchor, final, changed, protected=protection(anchor, history))
    status = {"changed": changed, "flags": flags, "state": "verified"}
    if flags:
        status["state"] = "unresolved"
        if budget.rechecks < 2:
            folder = out / "final-vs-origin"
            try:
                budget.ensure(windows=5 * len(flags), builds=10 * len(flags), final=True)
                budget.rechecks += 1
                pair = measure(engine, anchor, final, sorted(flags), folder,
                               before_window=lambda count: budget.window(count, final=True))
                require(replay(folder) == pair, "changed terminal evidence")
                status["pair"] = pair
                if preserved(pair, flags):
                    status["state"] = "verified_by_direct_pair"
                elif any(d["status"] == "loss" for d in pair["shapes"].values()):
                    status["state"] = "confirmed_loss"
            except StopBudget:
                status["reason"] = "insufficient_terminal_budget"
    save(out / "final-guard.json", status)
    return status


def request_decision(*, transport, budget, context, current, receipt, offer, history, folder):
    payload = judge_payload(context, current, receipt, offer, history)
    for attempt in range(2):
        try:
            decision = invoke(transport, budget, role="single_agent" if context["arm"] == "S" else "judge",
                              prompt=JUDGE, payload=payload, spec=judge_schema(offer["groups"]),
                              folder=folder / f"judge-{attempt}", limit=1024, model=context["model"])
            locked = binding(context, current, receipt, offer, decision, turn=len(history) + 1)
            return locked, decision
        except ValueError as exc:
            save(folder / f"reject-{attempt}.json", {"error": str(exc)[:300]})
            if "truncated" in str(exc) or budget.unknown:
                raise
    return None, None


def price_actions(permissions, budget):
    """Keep the independent terminal reload and challenge outside the model allowance."""
    from agent.hip_forge_usage import COMPLETION_CAP
    limits = budget.limits
    seconds = max(0, limits.seconds - (budget.clock()-budget.start) - limits.final_seconds)
    estimate = 630  # Step 3 observed joint request, not a guaranteed upper bound.
    capacity = max(0, min(int((seconds-limits.challenge_seconds)//estimate),
                          limits.requests-budget.requests,
                          (limits.tokens-budget.charged_tokens)//COMPLETION_CAP))
    def affordable(m):
        if m.startswith("split/") or budget.thinking=="off":
            return True
        return capacity>0 or (budget.thinking!="on" and m.startswith("catalog/"))
    filtered = {rid:[m for m in legal if affordable(m)] for rid,legal in permissions.items()}
    return filtered, dict(seconds_available=round(seconds,3),long_calls=capacity,
                          estimated_request_seconds=estimate,challenge_seconds=limits.challenge_seconds,
                          removed=[rid for rid,v in permissions.items() if v and not filtered[rid]])


def refresh_paid(state, permissions, history, current):
    """Drop stale paid hypotheses before advancing phases. The Judge can still change strategy."""
    if not state["plans"]:
        return
    kept = []
    for step in state["pending"]:
        rid, action = target_of(step["choice"])
        if action not in permissions.get(rid,()):
            continue
        if action.startswith("slot_patch/") and any(
                r.get("source_group")==variant_for(current,rid).source_sha256
                and r.get("mechanism")==action and r.get("strategy")==step.get("strategy")
                and set(r.get("reasons",())) & {"duplicate_device_code","gate0_unchanged_slot"}
                for r in history):
            continue
        kept.append(step)
    if state["pending"] and not kept:
        state.pop("signal",None)
    state["pending"] = kept
    if not kept:
        state["stage"] = 2


def hw_menu(current, permissions, history, *, stage, arm="M2"):
    """Charge source experiments to this trajectory. Do not change the other arms' menu."""
    if arm == "K":
        return {rid:[m for m in choices if m.startswith(("catalog/","split/"))]
                for rid,choices in permissions.items()}
    from agent.hip_forge_actions import JOINT
    custom_spent = any(r.get("action") == "custom_hip_patch" and r.get("mechanism") != JOINT for r in history)
    edited = [r.get("target") for r in history if r.get("action") == "slot_patch"]
    result = {}
    for rid, legal in permissions.items():
        trials = [r for r in history if r.get("target") == rid]
        catalog = [m for m in legal if m.startswith("catalog/")]
        if stage == 1 and catalog:
            result[rid] = catalog
            continue
        menu = [m for m in legal if m.startswith("split/")]
        slots = [m for m in legal if m.startswith("slot_patch/")]
        if len(edited) < 2 and rid not in edited:
            parent = variant_for(current, rid)
            if parent.primitive_id in ("generated_c0_body_scaffold", "custom_hip_patch"):
                slots.extend("slot_patch/"+k for k in loop_slots(parent.hip_source))
            menu.extend(slots)
        menu.extend(catalog)
        if (JOINT in legal and not any(r.get("mechanism") == JOINT for r in trials)
                and (not catalog or parameter_misses(trials) >= 2 or rid in edited)):
            menu.append(JOINT)
        # A source-only gap may have no legal alternative. Otherwise pay for
        # one full rewrite only after actual parameter trials on this branch.
        if (not custom_spent and "custom_hip_patch" in legal
                and (not catalog or parameter_misses(trials) >= 2
                     or rid in edited and not trials[-1].get("promote"))):
            menu.append("custom_hip_patch")
        result[rid] = menu
    return result


def hw_next(plan, history):
    """Bring the model's own step for a blocking control forward. Never redirect a proposal."""
    for i, step in enumerate(plan):
        if target_of(step["choice"])[1].startswith("split/"):
            return plan.pop(i)
    for rid in control_due(history):
        for i, step in enumerate(plan):
            if target_of(step["choice"])[0] == rid:
                return plan.pop(i)
    for i, step in enumerate(plan):
        if "retry_whole_group" in step.get("events", ()):
            return plan.pop(i)
    return plan.pop(0)


def m2_decision(transport, budget, context, current, offer, history, folder, state):
    """Consume the plan until evidence invalidates it. Never redirect a pending hypothesis."""
    if state["stage"] == 1 and state["plans"] and not state["pending"]:
        state["stage"] = 2
    stage = state["stage"]
    hardware = context.get("planner") == "hw_bottleneck"
    groups = (hw_groups if hardware else m2_groups)(offer["groups"], history, stage=stage)
    legal = set(choices(groups))
    if not legal:
        return None
    # A split opportunity or a new cooldown warrants an immediate look. Otherwise finish
    # the current batch, omitting resolved or no-longer-legal steps before requesting another.
    events = {(rid, m) for rid, items in offer["stall_cooldowns"].items() for m in items}
    events.update((rid, "split/" + key) for rid, g in groups.items() for key in g.get("split_options", {}))
    if hardware:
        events.update((rid, "two_parameter_misses") for rid, g in groups.items()
                      if "two_parameter_misses" in g["events"])
        events.update((rid, "retry_whole_group") for rid, g in groups.items()
                      if "retry_whole_group" in g["events"])
    new_events = events - state.get("events", set())
    if stage == 2 and new_events:
        if hardware:
            # A changed hypothesis in one group does not invalidate paid work in other
            # groups. They still have to pass the current legality and signal checks.
            changed = {rid for rid, _ in new_events}
            state["pending"] = [s for s in state["pending"] if target_of(s["choice"])[0] not in changed]
        else:
            state["pending"].clear()
    state["events"] = events
    state["pending"] = [s for s in state["pending"] if s["choice"] in legal]
    if hardware:
        state["pending"] = [s for s in state["pending"] if s["bottleneck"] in
                            (groups[target_of(s["choice"])[0]]["bottleneck_profile"]["ranked_tags"] or ["unknown"])]
    held = []
    if hardware and stage == 2 and state["pending"]:
        due = ({k for k, g in groups.items() if all(m.startswith("split/") for m in g["mechanisms"])}
               or set(control_due(history)).intersection(groups)
               or {k for k, g in groups.items() if "retry_whole_group" in g["events"]})
        planned = {target_of(s["choice"])[0] for s in state["pending"]}
        if due and not due.intersection(planned):
            # The responsible control was already visited. Keep paid hypotheses for
            # other groups, with the original batch binding, and request only the gap.
            held = [dict(s, batch=s.get("batch", state["batch"])) for s in state["pending"]]
            groups = {k: v for k, v in groups.items() if k in due}
            state["pending"] = []
    if not state["pending"]:
        # A persistent deficit alone is not a new observation. A failed compile
        # can motivate a different algorithm, a repeated graph cannot.
        last_change = next((r["round"] for r in reversed(history)
                            if r.get("statuses") or "repair_exhausted" in r.get("reasons", [])
                            or hardware and r.get("numeric_failure")), 0)
        signal = (stage, events, last_change)
        if state.get("signal") == signal:
            return None
        if hardware:
            previews = {}
            if offer.get("planner") == "hw_bottleneck":
                groups, previews = hw_routes(current, groups, history, offer["parent_bundle"])
                if not groups:
                    state["pending"] = held
                    if held:
                        selected = hw_next(held,history)
                        rid, _ = target_of(selected["choice"])
                        g = hw_groups(offer["groups"],history,stage=stage)[rid]
                        return dict(selected,events=g["events"],pending_gain=g["pending"])
                    return None
            def preview(rid, mechanisms, tried):
                if rid in previews:
                    return previews[rid]
                parent = dict(regime=rid, source=variant_for(current, rid).source_sha256,
                              parent_bundle=offer["parent_bundle"], round=len(history)+1)
                syntax = {}
                ranges = hw_grid_ranges(current, parent, mechanisms, tried, syntax=syntax)
                return ranges, syntax
            payload = hw_plan_payload(current, groups, history, stage, offer["remaining"], preview=preview)
            if "source_budget" in offer:
                payload["source_budget"] = offer["source_budget"]
                payload["priority"] = ("Rank the largest unresolved below-reference gaps first. "
                    "Long calls are an estimate across all groups. Do not spend the last one repeating "
                    "a failed edit. A fixed loop body cannot change launch, indexing bounds or barriers.")
        else:
            payload = m2_plan_payload(current, groups, history, stage, offer["remaining"])
        single = context.get("arm") == "S"
        prompt = HW_PLAN if hardware else M2_PLAN
        if single:
            prompt = prompt.replace("Hardware Judge.", "You plan, implement and repair your own optimizations.").replace(
                "Coder sets free knobs.", "You will set the knobs in your next call.")
        raw = invoke(transport, budget, role="single_agent" if single else "judge", prompt=prompt, payload=payload,
                     spec=m2_schema(groups, hardware=hardware), folder=folder / "judge-0",
                     limit=1536, model=context["model"])
        try:
            steps = m2_steps(groups, raw, stage=stage, hardware=hardware)
            if hardware:
                for step in steps:
                    step["events"] = groups[target_of(step["choice"])[0]]["events"]
        except ValueError as exc:
            raise ModelFailure("invalid_group_plan") from exc
        batch = {"stage": stage, "turn": len(history)+1, "evidence": digest(payload),
                 "last_observation": last_change, "steps": steps}
        save(folder / "batch.json", batch)
        state.update(plans=state["plans"]+1, pending=steps+held, batch=digest(batch), signal=signal)
    selected = hw_next(state["pending"], history) if hardware else state["pending"].pop(0)
    rid, _ = target_of(selected["choice"])
    return {**selected, "batch": selected.get("batch", state["batch"]), "events": groups[rid]["events"],
            "pending_gain": groups[rid]["pending"]}


def pending_evidence(result):
    """Retain whole passes separately. Only the ordinary final verdict may promote or split."""
    if result["promote"]:
        return {}
    pairs = {}
    for key in ("vs-parent_first", "parent_pair", "vs-anchor_first", "anchor_pair"):
        if key in result:
            rows = result[key]["shapes"]
            pairs[key] = {s: sorted(i for i in result["affected"] if rows[i]["status"] == s)
                          for s in ("gain", "flat", "unstable", "loss", "unconfirmed")}
    return pairs if any(v["gain"] for v in pairs.values()) else {}


def blocking_groups(current, result):
    """Identify only the controls that actually prevented a measured local win."""
    if result.get("promote") or not result.get("local_gains"):
        return []
    reasons = result["reasons"]
    if "early_cross_branch_not_preserved" in reasons:
        blocked = {s for s in result["early_flags"] if not checked_subset(result["parent_pair"], {s})}
    elif "unresolved_cross_branch_slowdown" in reasons or "cross_branch_not_preserved" in reasons:
        late = result["unchanged_flags"].keys() - result["early_flags"].keys()
        blocked = {s for s in late if not checked_subset(result.get("unchanged_pair", {}), {s})}
    else:
        return []
    return sorted(k for k, rows in group_shapes(current).items() if any(r["shape_id"] in blocked for r in rows))


def control_watch(history):
    """An unchanged path may raise the same late alarm on a different target."""
    controls = set()
    for row in history:
        controls.update(row.get("control_alerts", ()))
        if row.get("promote"):
            controls.difference_update(row["confirmed_speed"])
    return sorted(controls)


def run_challenge(*, engine, current, receipt, anchor, trial, context, history, budget, record, path,
                  verify, knobs):
    verify()
    # M2 holds the second recheck for the terminal comparison. Earlier alerts
    # can still be included in the next paid pair, without additional retries.
    m2 = context["arm"] == "M2" or context.get("planner") == "hw_bottleneck"
    can_repeat = budget.rechecks < (1 if m2 else 2)
    watch = control_watch(history) if m2 and not can_repeat else ()
    result = challenge(
        engine=engine, parent=current, parent_eval=receipt, anchor_eval=anchor, trial=trial, folder=path,
        context=context, protected=protection(anchor, history),
        seen={r["graph_key"] for r in history if r.get("graph_key")}, watch=watch,
        rechecks=int(can_repeat), before_window=budget.window, before_build=budget.build)
    budget.rechecks += result["rechecks"]
    if "diagnostic" in result:
        return None, GateOutcome(False, result["reasons"][0], result["diagnostic"])
    record.update(**summarize(result), knobs=knobs, challenge=str(path))
    if m2 and (blocked := blocking_groups(current, result)):
        record["blocked_by"] = blocked
    if m2 and (result.get("early_flags") or result.get("unchanged_flags")):
        record["control_alerts"] = sorted(set(result["early_flags"]) | set(result.get("unchanged_flags", {})))
    if m2 and (partial := pending_evidence(result)):
        record["partial"] = partial
        save(path / "pending-gain.json", {"parent": result["parent_id"], "source": record["source_group"],
             "candidate": result["candidate"]["candidate_id"], "graph": result["graph_key"],
             "local_gains": result["local_gains"], "passes": partial, "deployed": False})
    if "candidate" in result:
        rid = record["target"] if record["action"] != "split" else record["split_evidence"]["rule"]["child_regime"]
        previous = next((r.get("knobs") for r in reversed(history) if r.get("target") == rid
                         and r.get("promote") and r.get("action") == "instantiate_skeleton"), None)
        facts, diff = difference(current, trial, left=receipt, right=result["candidate"], rid=rid,
                                 action=record["action"], before=previous, after=knobs)
        save(path / "mechanism.json", {"facts": facts, "diff": diff})
        record["category"] = facts["category"]
        record["isa_delta"] = {sid: {k: f[k] for k in ("same_launch", "same_text", "static_before",
                                                       "static_after")} for sid, f in facts["changes"].items()}
        if context.get("planner") == "hw_bottleneck" and facts["changes"]:
            # difference() verified both executed reports, including the actual dispatch.
            from optimization.hip_geometry_routing import graph_map
            graphs = [graph_map(read(side["report"])) for side in (receipt, result["candidate"])]
            record["measured_launch"] = {
                sid: {k: [g[sid]["calls"][0][k] for g in graphs] for k in ("grid", "block")}
                for sid in facts["changes"]}
    if result["promote"]:
        verify()
        record["confirmed_speed"] = {
            sid: min(result["candidate"]["wall"][sid], result["reload"]["wall"][sid])
            for sid in result["affected"]}
        return path / "confirmed.json", None
    return None, None


def hw_grid_ranges(current, parent, mechanisms, tried, *, syntax=None):
    """Grid bounds per shape. A joint trial must still resolve one actual tuple."""
    ranges = {}
    for m in mechanisms:
        if action_of(m) != "instantiate_skeleton":
            continue
        spec = proposal_schema(current.task_key, m, "preview")
        _, options = hw_launch_options(current, {**parent, "mechanism": m}, spec, [], tried,
                                       tag="preview", attempt=0)
        if options.get("launch_tuple"):
            table = options["analytical_roofline"]["by_tuple"]
            counts = zip(*(grid for _, grid in table.values()), strict=True)
            ranges[m] = [[min(v), max(v)] for v in counts]
            if syntax is not None:
                syntax[m] = sorted({t for traits in options["source_syntax"].values()
                                    for t in traits["wide_types"]})
    return ranges


def hw_launch_options(current, locked, spec, rejected, tried, *, tag, attempt, slots=True):
    """Compact small integer grammars using the existing factory. No candidate timing or ranking."""
    from agent.hip_forge_roles import enum, schema
    from agent.hip_forge_bottleneck import source_traits
    mechanism = locked["mechanism"]
    if action_of(mechanism) != "instantiate_skeleton":
        return spec, {}
    props = spec["properties"]
    domains = {k: v["enum"] for k, v in props.items() if "enum" in v and k not in ("ticket", "action")}
    fields = [k for k, values in domains.items() if len(values) > 1]
    # Unbounded/large domains retain the original independent grammar and normal preflight.
    if (not fields or math.prod(len(domains[k]) for k in fields) > 128
            or any(type(v) is not int for k in fields for v in domains[k])):
        return spec, {}
    previous = [x["knobs"] for x in tried if x["mechanism"] == mechanism and "knobs" in x]
    rows = group_shapes(current)[locked["regime"]]
    geometry, traits = {}, {}
    for values in product(*(domains[k] for k in fields)):
        params = {**{k: v[0] for k, v in domains.items() if len(v) == 1}, **dict(zip(fields, values))}
        if any(all(r.get(k) == v for k, v in params.items()) for r in [*previous, *rejected]):
            continue
        reply = dict(ticket=tag, action="instantiate_skeleton", steps="", risk="", **params)
        try:
            variant, _ = materialize_action(current, locked, reply, tag=tag,
                                             arm=locked.get("context", {}).get("arm", "M2"),
                                             attempt=attempt, slots=slots)
            if not preflight_hip_variant_v7(current.abi, variant, rows, custom_splits=current.custom_splits).passed:
                continue
            launches = [variant.launch_spec.resolve_for_dims(current.abi.axes, r["values"], len(current.abi.args))
                        for r in rows]
        except (TypeError, ValueError, OverflowError):
            continue
        key = "/".join(map(str, values))
        geometry[key] = [math.prod(launches[0]["block"]), [math.prod(v["grid"]) for v in launches]]
        traits[key] = source_traits(variant.hip_source)
    if not geometry:
        return spec, {"launch_tuple": [], "launch_order":fields, "source_syntax":{},
                      "analytical_roofline":{"by_tuple":{}}}
    out = {k: v for k, v in props.items() if k not in fields and k not in ("steps", "risk")}
    out.update(launch_tuple=enum(geometry), steps=props["steps"], risk=props["risk"])
    return schema(out), {"launch_order": fields, "launch_tuple": list(geometry), "source_syntax": traits,
                         "analytical_roofline": {"columns": ["block_threads", "grid_blocks_in_shape_order"],
                                                 "by_tuple": geometry}}


def hw_domain(current, parent, group, tried, *, tag, attempt=0, rejected=(), slots=True):
    spec = proposal_schema(current.task_key, parent["mechanism"], tag)
    domains = {k:v["enum"] for k,v in spec["properties"].items()
               if k not in ("action","ticket") and "enum" in v}
    if group.get("failed_arithmetic") and "precision" in domains:
        domains["precision"] = [p for p in domains["precision"] if p!=group["failed_arithmetic"]]
    tiles = routes.tile_options(group, domains)
    if tiles:
        if "bk" in domains and "pipeline" in domains:
            allowed = routes.tile_domain(tiles["launch_tuple"],domains)
            tiles["launch_tuple"] = allowed["launch_tuple"]
            table = tiles["analytical_roofline"]["by_tuple"]
            tiles["analytical_roofline"]["by_tuple"] = {k:table[k] for k in allowed["launch_tuple"]}
        return tiles, domains
    _, opt = hw_launch_options(current,parent,spec,rejected,tried,tag=tag,attempt=attempt,slots=slots)
    return opt, domains


def hw_routes(current, groups, history, bundle):
    memory = proposal_memory(current,history,groups,m2=True)["tried_knobs_by_target"]
    planned, previews = {}, {}
    for rid, group in groups.items():
        parent = dict(regime=rid, source=variant_for(current,rid).source_sha256,
                      parent_bundle=bundle, round=len(history)+1)
        domains, ranges, syntax = {}, {}, {}
        for mechanism in group["mechanisms"]:
            if not mechanism.startswith("catalog/"):
                continue
            opt, knobs = hw_domain(current,dict(parent,mechanism=mechanism),group,memory[rid],tag="preview")
            domains[mechanism] = opt, knobs
            if opt.get("launch_tuple"):
                counts = zip(*(grid for _,grid in opt["analytical_roofline"]["by_tuple"].values()),strict=True)
                ranges[mechanism] = [[min(v),max(v)] for v in counts]
                if opt["source_syntax"]:
                    syntax[mechanism] = sorted({t for x in opt["source_syntax"].values() for t in x["wide_types"]})
        item = dict(group, routes=routes.menu(group,domains))
        source = variant_for(current, rid).hip_source
        bind_edits(item, {m: _slot_text(source, m.split("/",1)[1]) for m in group["mechanisms"]
                          if m.startswith("slot_patch/")})
        if item["routes"]:
            allowed = list(dict.fromkeys(c.split("|")[1] for c in item["routes"]))
            planned[rid] = dict(item, mechanisms=allowed)
            previews[rid] = tuple({k:v for k,v in d.items() if k in allowed} for d in (ranges,syntax))
    return planned, previews


def hw_route_request(current, locked, group, decision, tried, rejected, tag, attempt, slots):
    from agent.hip_forge_roles import enum, schema
    spec = proposal_schema(current.task_key,locked["mechanism"],tag)
    opts, domains = hw_domain(current,locked,group,tried,tag=tag,attempt=attempt,rejected=rejected,slots=slots)
    if not opts:
        return spec, {}
    keys = routes.select_keys({**group,"unblocks":"blocking_other_gains" in decision["events"]},
                              opts,domains,decision["strategy"])
    if not keys:
        return None, {}
    props = spec["properties"]
    out = {k:v for k,v in props.items() if k not in opts["launch_order"] and k not in ("steps","risk")}
    if "bk" in domains and "pipeline" in domains:
        valid = routes.tile_domain(keys, domains, rejected[-1] if rejected else None)
        keys = valid["launch_tuple"]
        if not keys:
            return None, {}
        for field, values in valid["fields"].items():
            out[field] = dict(out[field], enum=values)
        opts["constraints"] = dict(
            source="factory_validation",
            layout_by_precision=valid["layout"],
            bk_exceptions={k:v for k,v in valid["depths"].items() if set(v)!=set(valid["fields"]["bk"])},
            one_field_repairs=valid["one_field_repairs"],
            rule="Match precision, b_layout and both pads. Depths need a legal completion. "
                 "For a rejected tuple, each one_field_repairs option is valid with all other fields unchanged.")
    opts["launch_tuple"] = keys
    opts["analytical_roofline"].update(routes.packing_costs(opts, domains))
    out.update(launch_tuple=enum(keys), steps=props["steps"],risk=props["risk"])
    table = opts["analytical_roofline"]["by_tuple"]
    opts["analytical_roofline"]["by_tuple"] = {k:table[k] for k in keys}
    opts["source_syntax"] = {k:v for k,v in opts["source_syntax"].items() if k in keys}
    return schema(out), opts


def hw_numeric_feedback(group, status, mechanism, knobs):
    """Only the public Gate 2 error summary. Never forward case names or test patterns."""
    info = {"stage": status.failed_stage, "mechanism": mechanism, "knobs": knobs}
    shapes = {d["shape"]: d["dims"] for d in group["details"]}
    try:
        cases = ast.literal_eval(status.diagnostic.removeprefix("numeric_fail "))
    except (SyntaxError, ValueError):
        return info
    errors = []
    for case in cases if isinstance(cases, list) else []:
        if not isinstance(case, dict) or case.get("shape_id") not in shapes:
            continue
        fields = {k: case[k] for k in ("bad_element_count", "max_abs_error")
                  if type(case.get(k)) in (int, float) and math.isfinite(case[k])}
        errors.append({"dims": shapes[case["shape_id"]], **fields})
    if errors:
        info["measured"] = errors
    return info


def implement(*, engine, transport, context, current, receipt, anchor, offer, history, budget,
              folder, locked, decision, record, slots=True):
    target, mechanism = locked["regime"], locked["mechanism"]
    arm = context["arm"]
    action = action_of(mechanism)
    check = dict(context=context, current=current, receipt=receipt, offer=offer,
                 decision=decision, turn=len(history) + 1, target=target)
    group = offer["groups"][target]
    if arm!="F" and "change_arithmetic" in decision.get("events",()):
        previous = next((r for r in reversed(history) if r.get("target")==target),{})
        failed = (previous.get("numeric_failure") or {}).get("knobs",{}).get("precision")
        if failed:
            group = dict(group,failed_arithmetic=failed)
    hardware = context.get("planner") == "hw_bottleneck"
    require(arm != "K" or action in ("instantiate_skeleton","split"), "K cannot edit source")
    recent = [] if hardware or arm == "M2" else judge_payload(context, current, receipt, offer, history)["groups"][target]["prior_attempts"]
    rows = group_shapes(current)[target]
    failure = None
    record.update(target=target, mechanism=mechanism, action=action, attempts=[])
    if hardware:
        if arm == "F":
            from agent.hip_forge_arms import fixed_profile
            group = fixed_profile(read(folder.parent/"round-01/offer.json")["groups"][target], rows)
        record.update(bottleneck=decision["bottleneck"], strategy=decision["strategy"],
                      profile_sha256=digest(group["bottleneck_profile"]))
    if arm == "M2" or hardware:
        record.update(stage=decision["stage"], intent=decision["hypothesis"], batch=decision["batch"],
                      source_group=locked["source"],
                      group_launch=digest(variant_for(current, target).launch_spec.to_dict()))
    def verify():
        return verify_binding(locked, **check)
    if action == "split":
        verify()
        proposal, key, option = build_split(current, receipt, locked, history, arm=arm)
        n = len(anchor["wall"])
        budget.check_round(n, dual=receipt["candidate_id"] != anchor["candidate_id"], requests=0, domain_size=n)
        record.update(split_key=key, split_evidence=option)
        installed, error = run_challenge(
            engine=engine, current=current, receipt=receipt, anchor=anchor, trial=proposal, context=context,
            history=history, budget=budget, record=record, path=folder / "split", verify=verify, knobs={})
        if error:
            record["reasons"] = ["split_validation_failed", error.failed_stage]
        return installed
    rejected = []
    corrected_duplicate = False
    tried = (proposal_memory(current, history, [target], m2=True)["tried_knobs_by_target"][target]
             if (hardware or arm == "M2") and action == "instantiate_skeleton" else ())
    repairs = 1 if hardware and action in ("slot_patch", "custom_hip_patch") else 2
    for attempt in range(repairs+1):
        tag = verify_binding(locked, **check)
        if attempt:
            tag = repair_binding(locked, failure, attempt)
        tag = tag[:20]
        step = folder / f"code-{attempt}"
        if hardware:
            if action == "instantiate_skeleton" and decision.get("route"):
                spec, options = hw_route_request(current,locked,group,decision,tried,rejected,tag,attempt,slots)
                if spec is None:
                    record["reasons"] = ["repair_exhausted" if attempt else "unchanged_route","depleted_route"]
                    return None
            else:
                spec, options = hw_launch_options(current, locked, proposal_schema(current.task_key, mechanism, tag),
                                                  rejected, tried, tag=tag, attempt=attempt, slots=slots)
            payload = hw_coder_payload(current, locked, group, decision, [] if arm=="F" else history,
                                       spec, failure, options=options)
            if arm == "F":
                payload["tried_knobs_by_target"] = proposal_memory(
                    current, history, [target], m2=True)["tried_knobs_by_target"]
        else:
            spec, options = proposal_request(current.task_key, mechanism, tag, rejected, tried=tried,
                                             wave_rows=arm == "M2")
            payload = code_payload(current, locked, group, decision, recent, failure=failure, options=options,
                                   history=history)
            if arm == "M2":
                payload = m2_coder_payload(payload, history, group)
        payload.update(ticket=tag, repairs_remaining=repairs-attempt)
        if hardware and arm != "M2" and options.get("constraints"):
            spec = routes.conditional_tiles(spec)
        role = "single_agent" if arm == "S" else ("debugger" if attempt else "coder")
        prompt = proposal_prompt(action, repair=attempt > 0, single=arm == "S")
        if mechanism == "custom_hip_patch/launch_body":
            prompt = prompt.replace("Write complete new device_helpers (empty if not needed) and kernel_body.",
                                    "Reuse the unchanged parent device helpers. Rewrite only kernel_body together "
                                    "with grid, block and shared memory. Match indexing to the new launch.")
        reply = invoke(transport, budget, role=role,
                       prompt=prompt + (HW_CODE if hardware else ""),
                       payload=payload, spec=spec, folder=step, model=context["model"],
                       limit=4096 if action == "custom_hip_patch" else 2048 if action == "slot_patch" else 1024)
        check_id = verify_binding(locked, **check)
        require(reply["ticket"] == tag and read(folder / "binding.json") == locked, "late response")
        log = {"response": digest(reply), "role": role, "ticket": tag}
        record["attempts"].append(log)
        decoded = decode_proposal(reply, options)
        actual = implementation(decoded)
        log["proposal"] = proposal_identity(locked, actual)
        duplicate = duplicate_rejection(locked, reply, log["proposal"], payload["tried_knobs_by_target"][target])
        if duplicate:
            log["stage"] = duplicate["stage"]
            save(step / "rejection.json", duplicate)
            if arm == "F" or corrected_duplicate or attempt == repairs:
                record["reasons"] = [log["stage"]] + (["scheduled_skip"] if arm == "F" else [])
                return None
            # The correction spends one of the original two repairs. No extra call or build allowance.
            corrected_duplicate = True
            failure = duplicate
            rejected.append(actual)
            continue
        if (hardware and action == "slot_patch"
                and same_code(payload["only_editable_body"], decoded["replacement_code"])):
            log["stage"] = "gate0_unchanged_slot"
            failure = dict(stage=log["stage"], binding=check_id, response=reply,
                           diagnostic="Unchanged executable tokens. Edit this span, preserving its contract. "
                                      + payload["edit_contract"])
            save(step / "rejection.json", failure)
            record["reasons"] = ["unchanged_route",log["stage"]]
            return None
        if actual in rejected:
            log["stage"] = "gate0_repeated_failure"
            save(step / "rejection.json", {"stage": log["stage"], "binding": check_id,
                                           "response": reply, "previous_attempt": rejected.index(actual)})
            record["reasons"] = ["repeated_repair", log["stage"]]
            return None
        variant = None
        try:
            if hardware:
                hw_write_feedback(decoded)
                if options.get("constraints"):
                    routes.check_tile(decoded)
            if hardware and mechanism.startswith("slot_patch/"+PREFIX):
                validate(decoded, spec)
                variant, knobs = local_variant(variant_for(current, target), locked, decoded)
            else:
                variant, knobs = materialize_action(current, locked, decoded, tag=tag, arm=arm, attempt=attempt,
                                                    slots=slots)
            save(step / "variant.json", variant.to_dict())
            log.update(source=variant.source_sha256, knobs=knobs)
            if hardware and action == "instantiate_skeleton" and decision["strategy"] == "more_blocks":
                launches = [variant.launch_spec.resolve_for_dims(current.abi.axes,r["values"],len(current.abi.args))
                            for r in rows]
                require(routes.more([math.prod(v["grid"]) for v in launches],
                                    [math.prod(r["grid"]) for r in group["details"]]),
                        "requested grid increase missing in materialized launch")
            gate = preflight_hip_variant_v7(current.abi, variant, rows, custom_splits=current.custom_splits)
            status = GateOutcome(gate.passed, "gate0_preflight", json.dumps(gate.errors))
        except (TypeError, ValueError, OverflowError) as exc:
            status = GateOutcome(False, "gate0_materialize", str(exc))
        if status.passed:
            installed, status = run_challenge(
                engine=engine, current=current, receipt=receipt, anchor=anchor, trial=current.with_variant(variant),
                context=context, history=history, budget=budget, record=record, path=step / "challenge",
                verify=verify, knobs=knobs)
            if status is None:
                return installed
        failure = {**_public(status), "response": reply, "binding": check_id, "candidate": digest(log),
                   "prior_source": variant.hip_source if variant else None}
        rejected.append(actual)
        log["stage"] = status.failed_stage
        save(step / "rejection.json", failure)
        if (hardware and action == "instantiate_skeleton" and status.failed_stage.startswith("gate2")
                and "numeric_fail" in str(status.diagnostic)):
            # The Coder is locked to this arithmetic family. Give the failure
            # back to the Judge instead of retrying it twice with new launch knobs.
            record.update(numeric_failure=hw_numeric_feedback(group, status, mechanism, log["proposal"]["knobs"]),
                          reasons=["numeric_replan", status.failed_stage])
            return None
    record["reasons"] = ["repair_exhausted", failure["stage"]]
    return None


def pilot_slot_start(engine, current, initial, out, context):
    """A controlled template parent is measured on all shapes before a slot test."""
    rid = "large_streaming"
    var, _, _ = materialize_candidate_variant(
        task_key=current.task_key, regime_id=rid, round_idx=0, attempt_tag="control",
        response={"action": "instantiate_skeleton", "knobs_json": "{}"},
        parent_bundle_id=initial["candidate_id"])
    gate = preflight_hip_variant_v7(current.abi, var, group_shapes(current)[rid])
    require(gate.passed, "invalid slot control")
    parent = current.with_variant(var)
    measured, status = evaluate(engine, parent, out / "slot-parent", reference=read(initial["report"]))
    require(status.passed, "slot control is not a correct parent")
    verify_routes(parent, read(measured["report"]))
    snapshot(parent, engine.store, out / "slot-start.json", receipt=measured, context=context)
    return restore(out / "slot-start.json", engine.store, context=context)


def pilot_actions(permissions, channel):
    if channel == "rewrite":
        return {rid: [a for a in menu if a == "custom_hip_patch"] for rid, menu in permissions.items()}
    if channel == "slot":
        return {rid: [a for a in menu if a.startswith("slot_patch/")] for rid, menu in permissions.items()}
    return permissions


def run_search(engine, transport, args, context, out, limits, *, pilot=False, start_time=None):
    hardware = context.get("planner") == "hw_bottleneck"
    m2 = context["arm"] == "M2" or hardware
    current, anchor = shared_start(engine, context, args["start"], out, pilot=pilot and not args.get("calibrate"))
    initial_profile = None
    if not pilot or args.get("calibrate"):
        from pathlib import Path
        origin = Path(args["start"])
        initial_profile = read(origin / "profile/profile.json")
        shared = read(origin / "origin.json")
        require(initial_profile == shared["profile"]
                and initial_profile["candidate_id"] == anchor["candidate_id"]
                and initial_profile["report"] == (shared["initial_receipt"] if m2 else anchor)["report_sha256"]
                and initial_profile["pci"] == context["pci"], "incorrect shared profile")
    p0 = read(out / "provenance.json")["origin"]
    assisted = p0 == "B"
    require(p0 == context.get("p0","C0") and (not assisted or hardware and context["arm"]!="M2"),
            "unregistered or assisted search start")
    channel = context.get("test_channel")
    require(channel is None or pilot, "no forced mechanism in experimental search")
    marker = out / "start.json"
    if channel == "slot":
        current, anchor = pilot_slot_start(engine, current, anchor, out, context)
        marker = out / "slot-start.json"
    budget = Ledger(limits, start_time=start_time, thinking=context.get("thinking"), shape_count=len(anchor["wall"]))
    if m2 and (not context.get("planner") or context.get("paired_origin_sha256")):
        budget.build()  # Fresh C0 timing belongs to this arm's existing budget.
    if hardware:
        from agent.hip_forge_bottleneck import HARDWARE, THRESHOLDS, attach_profiles, pmc_extras, workloads
        from agent.hip_forge_runtime import sha
        from runner.task_registry import get_task_adapter
        from scripts.hip_forge_roofline import calibration
        task = get_task_adapter(current.task_key).task
        raw = read(anchor["report"])
        work = workloads(task.reference.reference, task.input_names, raw["inputs"]["cases"].values())
        roof = calibration(args["card"], context["pci"], context["commit"])
        base = origin / "profile/base/out.txt"
        if initial_profile.get("metrics") and base.is_file():
            graph = verify_routes(current, raw)[initial_profile["shape_id"]]
            if graph["graph_sha256"] == initial_profile["graph"]:
                counters = initial_profile["metrics"]
                extra = pmc_extras(base.read_text(encoding="utf8", errors="replace"), graph["calls"][0],
                                   counters.get("kernel_time_us"))
                initial_profile = {**initial_profile, "metrics": {**counters, **extra}}
                roof["pmc_base_sha256"] = sha(base)
        save(out / "roofline.json", {"calibration": roof, "workloads": work, "limits": HARDWARE,
                                     "thresholds": THRESHOLDS, "anchor": anchor["report_sha256"],
                                     "formal_performance_eligible": False})
    history = []
    receipt = anchor
    stop = "round_limit"
    plan_hash = None
    prefix = None
    planning = {"stage": 1, "plans": 0, "pending": []}
    for turn in range(1, limits.rounds + 1):
        begin = time.monotonic()
        folder = out / f"round-{turn:02d}"
        card = admit(folder, engine.selected_card["runtime_index"])
        require(card["pci_bus_id"] == context["pci"], "changed physical card")
        current, receipt = restore(marker, engine.store, context=context, allow_assisted=assisted)
        pool = split_pool(current, receipt, history, rebase=m2)
        permissions = pilot_actions(actions(current, context["arm"], splits=pool, hardware=hardware), channel)
        source_budget = None
        if hardware and channel is None:
            if context["arm"] == "F" and turn > 1:
                planning["stage"] = 1 if turn <= len(read(out/"round-01/offer.json")["groups"]) else 2
            elif planning["stage"] == 1 and planning["plans"] and not planning["pending"]:
                planning["stage"] = 2
            original = permissions
            stage = planning["stage"]
            permissions = hw_menu(current,original,history,stage=stage,arm=context["arm"])
            if context["arm"] in ("M","S","K") and budget.thinking:
                permissions,source_budget = price_actions(permissions,budget)
                refresh_paid(planning,permissions,history,current)
                if planning["stage"]!=stage:
                    revised = hw_menu(current,original,history,stage=planning["stage"],arm=context["arm"])
                    permissions,source_budget = price_actions(revised,budget)
        offer = selection(current, receipt, history, budget, permissions,
                          dual=receipt["candidate_id"] != anchor["candidate_id"], include_spread=m2,
                          hardware=hardware)
        attach(offer, initial_profile, receipt)
        if source_budget:
            offer["source_budget"] = source_budget
            for rid in source_budget["removed"]:
                if offer["blocked"].get(rid)=="no_legal_mechanism":
                    offer["blocked"][rid]="budget"
        if hardware:
            attach_profiles(offer, work, roof["rates"])
            offer.update(planner=context["planner"], calibration_sha256=roof["sha256"],
                         parent_bundle=receipt["candidate_id"])
        for rid, options in pool.items():
            if rid in offer["groups"] and any(m.startswith("split/") for m in offer["groups"][rid]["mechanisms"]):
                offer["groups"][rid]["split_options"] = options
        save(folder / "offer.json", offer)
        if not offer["groups"]:
            stop = ("budget:action" if source_budget and "budget" in offer["blocked"].values()
                    else stop_reason(offer["blocked"]))
            break
        item = {"round": turn, "parent_id": receipt["candidate_id"], "promote": False}
        before_tokens = budget.tokens
        installed = None
        try:
            if m2 and context["arm"] != "F":
                decision = m2_decision(transport, budget, context, current, offer, history, folder, planning)
                if decision is None:
                    stop = "no_refinement_event"
                    break
                locked = binding(context, current, receipt, offer, decision, turn=turn)
            elif context["arm"] == "F":
                if turn == 1:
                    plan_hash = freeze_plan(transport, budget, context, current, receipt, offer, out)
                decision = read_step(out / "fixed-plan.json", plan_hash, context, turn, choices(offer["groups"]))
                locked = binding(context, current, receipt, offer, decision, turn=turn) if decision else None
                item["plan_hash"] = plan_hash
            else:
                locked, decision = request_decision(
                    transport=transport, budget=budget, context=context, current=current, receipt=receipt,
                    offer=offer, history=history, folder=folder)
            if locked is None:
                item["reasons"] = ["scheduled_skip" if plan_hash else "invalid_decision"]
            else:
                save(folder / "binding.json", locked)
                save(folder / "decision.json", decision)
                installed = implement(
                    engine=engine, transport=transport, context=context, current=current, receipt=receipt,
                    anchor=anchor, offer=offer, history=history, budget=budget, folder=folder,
                    locked=locked, decision=decision, record=item)
        except ModelFailure as exc:
            item["reasons"] = ["model:" + str(exc)]
            if (budget.unknown or str(exc) == "service_error" or (context["arm"] == "F" and not plan_hash)
                    or (m2 and "target" not in item)):
                stop = "model_failure"
        except StopBudget as exc:
            stop = "budget:" + str(exc)
            item["reasons"] = [stop]
        if installed:
            current, receipt = restore(installed, engine.store, context=context, allow_assisted=assisted)
            marker = installed
        if turn == 8 and not pilot and not stop.startswith("budget:") and stop != "model_failure":
            # An independent read-only milestone. Scores must not feed the next decision.
            try:
                budget.ensure(builds=budget.shape_count, seconds=limits.final_seconds / 2)
                budget.build()
                prefix, status = evaluate(engine, current, out / "prefix-08", reference=read(receipt["report"]))
                require(status.passed and prefix["candidate_id"] == receipt["candidate_id"]
                        and verify_routes(current, read(prefix["report"]))
                        == verify_routes(current, read(receipt["report"])), "invalid milestone")
            except StopBudget as exc:
                stop = "budget:" + str(exc)
        if context.get("planner"):
            item["round_tokens"] = budget.tokens-before_tokens if not budget.unknown else None
        item.update(selected=receipt["candidate_id"], checkpoint=str(marker),
                    budget=budget.snapshot(), elapsed=time.monotonic() - begin)
        save(folder / "settled.json", item)
        history.append(item)
        if stop.startswith("budget:") or stop == "model_failure":
            break
    begin = time.monotonic()
    selected, receipt = restore(marker, engine.store, context=context, allow_assisted=assisted)
    budget.build(final=True)
    last, status = evaluate(engine, selected, out / "final", reference=read(receipt["report"]))
    require(status.passed and last["candidate_id"] == receipt["candidate_id"]
            and verify_routes(selected, read(last["report"])) == verify_routes(selected, read(receipt["report"])),
            "independent final verification failed")
    guard = final_guard(engine, out, selected, anchor, last, history, budget) if not pilot else None
    origin = "controlled_template" if channel == "slot" else p0
    release = bool(guard and guard["state"].startswith("verified"))
    delivery = {}
    if context.get("p0"):
        from optimization.hip_forge_envelope import delivery_floor
        delivery = dict(autonomous_c0_pass=not assisted, package_correct=status.passed,
                        delivery_ready=release and min(last["wall"].values()) >= delivery_floor())
    return {"origin": origin, "controlled": bool(channel), "arm": context["arm"], "plan_hash": plan_hash,
            "terminal": guard, "release": release, **delivery,
            "pilot": pilot, "baseline": anchor, "prefix": prefix,
            "rounds": history, "selected": str(marker), "final": last, "final_seconds": time.monotonic()-begin,
            "ledger": budget.snapshot(), "stop": stop}


def check_roles(engine, transport, args, context, out):
    """Check one action or two precommitted steps without changing any calibrated budget."""
    n = 2 if context["arm"] == "F" else 1
    limits = Limits(n, 5*n, 70000*n, 1100*n, 150, 200, 100*n, 300*n)
    return run_search(engine, transport, args, context, out, limits, pilot=True)
