"""Mechanism availability, immutable F schedule and evidence-backed geometry challenges."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent.hip_forge_generation import digest, save
from agent.hip_forge_roles import STRING, choices, enum, invoke, judge_payload, schema, target_of
from agent.hip_forge_runtime import read, require
from optimization.hip_geometry_routing import (
    group_shapes, split_options, split_portfolio, variant_for,
)
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant
from optimization.hip_v7_preflight import preflight_hip_variant_v7


def planned_steps(groups, rounds):
    """Declare an ordered plan, including conditional channels, before any candidate runs."""
    options = choices(groups)
    for rid, g in groups.items():
        options.append(rid + "::core_if_present")
        if len(g["details"]) >= 4:
            options.append(rid + "::split_if_legal")
    props = {}
    for n in range(1, rounds + 1):
        props[f"step_{n:02d}"] = enum(options)
        props[f"hypothesis_{n:02d}"] = STRING
    return schema(props)


FIXED = (
    "You are the Judge. Commit a complete fixed schedule of group::mechanism choices now. "
    "The attention list uses PyTorch time divided by HIP time, so values below 1 need work. "
    "Cover every group, prioritize slow shapes and high excess_us, and plan distinct mechanisms. "
    "One action per step. State one concise, falsifiable hypothesis per step in under 18 words. "
    "core_if_present means patch the first authorized core slot on this parent if present, otherwise skip. "
    "split_if_legal means use the first legally supported geometry threshold by axis/operator order "
    "if such a conflict exists, otherwise skip. An infeasible choice costs the round. No reordering, "
    "no later access to performance data. Cover all groups before using any group three times."
)


def fixed_prompt(rounds):
    """Expose the actual required length. The decoder schema alone cannot tell the model when to stop."""
    require(type(rounds) is int and 1 <= rounds <= 16, "invalid plan length")
    return (
        f"Return one compact JSON object of exactly {rounds} steps ({2 * rounds} fields). "
        f"Start with step_01 and hypothesis_01. Continue the numbered pairs through step_{rounds:02d} "
        f"and hypothesis_{rounds:02d}, then close the object. Use every number without gaps. "
        "Group coverage is a minimum. After covering all groups, revisit them with new hypotheses "
        "until the final step. Use a comma between fields and no line breaks or padding. " + FIXED
    )


def hardware_schedule(current, offer, rounds):
    """Only initial measurements enter the fixed planner. Each later choice is conditional."""
    from agent.hip_forge_roles import hw_plan_payload, HW_CODE
    from agent.hip_forge_schedule import hw_groups
    from agent.hip_forge_search import hw_routes
    groups, previews = hw_routes(current, hw_groups(offer["groups"], [], stage=1), [], offer["parent_bundle"])
    payload = hw_plan_payload(current, groups, [], 1, rounds, preview=lambda rid, *_: previews[rid])
    sweep = len(offer["groups"])
    entries = {}
    for rid, g in groups.items():
        for route in g["routes"]:
            goal, mechanism, *site = route.split("|")
            tag, strategy = goal.split("/")
            key = rid+"::"+route
            step = dict(choice=rid+"::"+mechanism, bottleneck=tag, strategy=strategy,
                        events=g["events"], route=route)
            if site:
                step.update(edit_anchor=g["edit_sites"][mechanism][site[0]])
            entries[key] = step
            for conditional in ("core_if_present", "split_if_legal", "custom_hip_patch", "custom_hip_patch/launch_body"):
                if key == rid+"::"+goal+"|"+conditional:
                    continue
                if conditional == "split_if_legal" and len(g["details"]) < 4:
                    continue
                if conditional == "core_if_present" and strategy in (
                        "more_blocks", "pack_short_work", "partition_work", "shrink_lds", "localize"):
                    continue
                entries.setdefault(rid+"::"+goal+"|"+conditional, dict(
                    choice=rid+"::"+conditional, bottleneck=tag, strategy=strategy, events=g["events"]))
    require(entries, "no initial hardware routes")
    fields = {}
    for n in range(1, rounds+1):
        options = [key for key, step in entries.items() if n > sweep or "route" in step]
        fields[f"step_{n:02d}"] = enum(options)
        fields[f"hypothesis_{n:02d}"] = STRING
    payload["fixed_choices"] = list(entries)
    prompt = (fixed_prompt(rounds) + f" Choose group::tag/strategy|mechanism from fixed_choices. "
              f"Cover groups once in steps 1 through {sweep} using initial routes. Later conditional "
              "edits require an available slot or rewrite budget. An illegal step is skipped." + HW_CODE)
    return payload, prompt, schema(fields), entries


def freeze_plan(transport, budget, context, current, receipt, offer, out):
    require(context["arm"] == "F" and receipt["candidate_id"] and not current.custom_splits,
            "F requires intact common start")
    path = out / "fixed-plan.json"
    require(not path.exists() and not list(out.glob("round-*/code-*")), "late planning")
    limit = budget.limits.rounds
    if context.get("planner") == "hw_bottleneck":
        payload, prompt, spec, entries = hardware_schedule(current, offer, limit)
    else:
        payload = judge_payload(context, current, receipt, offer, [])
        prompt, spec, entries = fixed_prompt(limit), planned_steps(offer["groups"], limit), {}
    raw = invoke(transport, budget, role="fixed_judge", prompt=prompt, payload=payload,
                 spec=spec, folder=out / "planner",
                 limit=4096, model=context["model"])
    steps = [{"choice": raw[f"step_{n:02d}"], "hypothesis": raw[f"hypothesis_{n:02d}"],
              "falsifier": "No reproducible full-call gain with preserved correctness and protected shapes."}
             for n in range(1, limit + 1)]
    if entries:
        for i, step in enumerate(steps):
            step.update(entries[step["choice"]], stage=1 if i < len(offer["groups"]) else 2)
    data = {"context": context, "input": digest(payload), "anchor": receipt["candidate_id"],
            "steps": steps, "fallback": "conditional channel if authorized, otherwise skip",
            "charged": budget.snapshot()}
    save(path, data)
    return digest(data)


def read_step(path, stamp, context, number, allowed):
    """The selector receives a permission list only. Scores and attempt outcomes are inaccessible."""
    data = read(path)
    require(digest(data) == stamp and data["context"] == context and context["arm"] == "F"
            and 1 <= number <= len(data["steps"]), "unlocked or stale fixed plan")
    intent = data["steps"][number-1]
    rid, mech = target_of(intent["choice"])
    if mech in ("core_if_present", "split_if_legal"):
        prefix = rid + ("::slot_patch/" if mech == "core_if_present" else "::split/")
        choice = next((k for k in sorted(allowed) if k.startswith(prefix)), None)
    else:
        choice = intent["choice"]
    if choice not in allowed or not intent["hypothesis"].strip():
        return None
    decision = {**intent, "choice": choice, "fixed_step": number, "plan_hash": stamp}
    if context.get("planner") == "hw_bottleneck":
        decision["batch"] = stamp
    return decision


def fixed_profile(initial, rows):
    """After a split use only the initial evidence for the remaining public geometry."""
    ids = {r["shape_id"] for r in rows}
    profile = initial["bottleneck_profile"]
    keep = [(r,s) for r,s in zip(initial["details"],profile["shapes"],strict=True) if r["shape"] in ids]
    require(len(keep)==len(ids) and keep,"changed fixed geometry")
    return dict(initial, details=[r for r,_ in keep],
                bottleneck_profile=dict(profile,shapes=[s for _,s in keep]))


def split_pool(current, receipt, history, *, rebase=False):
    """A prior partial success can only propose a new whole challenge, never install a result."""
    pool = {}
    groups = group_shapes(current)
    tested = {e.get("split_key") for e in history}
    for item in history:
        rid = item.get("target")
        if (not item.get("challenge") or item.get("promote") or item.get("action") == "split"
                or rid not in groups
                or len(item.get("local_gains", [])) < 2):
            continue
        if item["parent_id"] != receipt["candidate_id"]:
            active = variant_for(current, rid)
            if (not rebase or item.get("source_group") != active.source_sha256
                    or item.get("group_launch") != digest(active.launch_spec.to_dict())):
                continue
        conflicts = item["statuses"]
        if set(conflicts) != {s["shape_id"] for s in groups[rid]}:
            continue
        for rule in split_options(current, rid, conflicts):
            key = f"{rule['expr']}{rule['op']}{rule['threshold']}-r{item['round']}"
            if key in tested:
                continue
            pool.setdefault(rid, {})[key] = {
                "rule": rule, "statuses": conflicts, "round": item["round"], "graph": item["graph_key"],
                "source": item["attempts"][-1]["source"],
            }
    return pool


def build_split(current, receipt, locked, history, *, arm):
    from optimization.hip_forge_gates import replay
    rid = locked["regime"]
    key = locked["mechanism"].split("/", 1)[1]
    staged = arm == "M2" or locked.get("context", {}).get("planner") == "hw_bottleneck"
    option = split_pool(current, receipt, history, rebase=staged)[rid][key]
    original = history[option["round"] - 1]
    root = Path(original["challenge"])
    result = read(root / "outcome.json")
    require(result["parent_id"] == original["parent_id"] and not result["promote"]
            and result["graph_key"] == option["graph"], "inactive split evidence")
    pair = replay(root / ("vs-parent-repeat" if "vs-parent_first" in result else "vs-parent"))
    require(pair == result["parent_pair"] and set(result["affected"]) == set(option["statuses"]) and
            {k: pair["shapes"][k]["status"] for k in result["affected"]} == option["statuses"],
            "changed split evidence")
    rule = option["rule"]
    parent = split_portfolio(current, rule, conflict=option["statuses"])
    raw = read(root.parent / "variant.json")
    if arm == "K":
        require(original["action"] == "instantiate_skeleton", "K cannot route to a source edit")
    variant = HIPRegimeVariant(raw["regime_id"], raw["hip_source"], HIPLaunchSpec.from_dict(raw["launch_spec"]),
                               raw["primitive_id"], raw["parent_regime_source"], raw["round_index"])
    require(variant.source_sha256 == option["source"] and variant.regime_id == rid
            and variant.parent_regime_source == original["parent_id"]
            and receipt["candidate_id"] == locked["parent_bundle"], "foreign split source")
    child = rule["child_regime"]
    proposal = replace(variant, regime_id=child, round_index=locked["round"],
                       parent_regime_source=locked["parent_bundle"])
    gate = preflight_hip_variant_v7(parent.abi, proposal, group_shapes(parent)[child],
                                   custom_splits=parent.custom_splits)
    require(gate.passed and variant_for(parent, child).source_sha256 == locked["source"], "bad child scope")
    return parent.with_variant(proposal), key, option
