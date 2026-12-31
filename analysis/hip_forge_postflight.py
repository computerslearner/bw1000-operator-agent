"""Independent Q07 postflight. Store each completed observation once outside the active trajectories."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

from agent.hip_forge_generation import digest, save
from agent.hip_forge_protocol import arms, cohort, stem
from agent.hip_forge_runtime import read, require, sha
from analysis.hip_forge_evidence import origin
from analysis.hip_forge_panel import panel, reference, task_metrics
from analysis.hip_forge_search_audit import trajectory
from runner.contract import ROOT


GUARD_FIELDS = ("stall_cooldowns", "precheck_duplicate_knobs", "early_stop_stalled")


def explain(steps, *, guard=None):
    """Count actual trial outcomes. Groups can lose several gains on a single rejected trial."""
    counts = Counter({key: (guard or {}).get(key, 0) for key in GUARD_FIELDS})
    if guard is None:
        counts["precheck_duplicate_knobs"] = sum(r.get("precheck_duplicate_knobs", 0) for r in steps)
    failures = Counter()
    uninstalled = []
    changes = []
    for step in steps:
        counts["rounds"] += 1
        counts["extended_rounds"] += int(step["round"] > 8)
        counts["promoted"] += int(step["promote"])
        counts["retained_promotions"] += bool(step["retained"])
        counts["extended_retained"] += bool(step["retained"] and step["round"] > 8)
        if step.get("review") and step["retained"] and step.get("category") in (
                "source_pending_review", "isolated_slot_pending_review"):
            changes.append(step["round"])
        if step["promote"]:
            continue
        reasons = set(step.get("reasons", []))
        statuses = step.get("statuses", {})
        if "precheck_duplicate_knobs" in reasons:
            category = "precheck_duplicate_knobs"
        elif "unchanged_route" in reasons:
            category = "unchanged_route"
        elif "repeated_repair" in reasons:
            category = "repeated_repair"
        elif "duplicate_device_code" in reasons:
            category = "equivalent_to_parent" if not step.get("executed") else "already_seen"
        elif "repair_exhausted" in reasons or "split_validation_failed" in reasons:
            category = "implementation_failed"
        elif any(x.startswith(("unresolved_cross_branch", "cross_branch_not_preserved",
                                "early_cross_branch_not_preserved")) for x in reasons):
            category = "unchanged_branch"
        elif "loss" in statuses.values():
            category = "direct_loss"
        elif "unstable" in statuses.values() or "unconfirmed" in statuses.values():
            category = "uncertain"
        elif "scheduled_skip" in reasons:
            category = "fixed_skip"
        elif any(x.startswith(("model:", "budget:")) for x in reasons):
            category = "interrupted"
        elif statuses and set(statuses.values()) == {"flat"}:
            category = "all_flat"
        else:
            category = "other_rejection"
        failures[category] += 1
        gains = sorted(sid for sid, s in statuses.items() if s == "gain")
        if gains:
            uninstalled.append({"round": step["round"], "target": step["target"], "direct_gains": gains,
                                "blocked_by": category})
    require(sum(failures.values()) + counts["promoted"] == len(steps), "incomplete trial accounting")
    return {"counts": dict(counts), "rejections": dict(failures), "direct_gains_not_installed": uninstalled,
            "reversal_review": changes}


def audit_path(block, arm, name):
    path = block / "q07-audit"
    if arm != "origin":
        path = path / "arms"
    return path / (name + ".json")


def audit_member(task, index, arm, original, *, root=ROOT):
    """Rebuild a receipt from raw records. Cache only public fields, never requests, inputs, or seeds."""
    cfg = cohort()
    order = arms(cfg, task, index)
    require(arm in ["origin", *order], "unregistered arm")
    block = root.parent / "observations"
    name = stem(task, index) + arm
    active = block / "q07" / name
    targets = list(block.glob(f"v7*/{task}/result.json"))
    require(len(targets) == 1, "ambiguous frozen reference")
    baseline = reference(targets[0].parent, original, cfg)
    item = origin(active) if arm == "origin" else trajectory(active)
    require(item["task"] == task and item["index"] == index and item["arm"] == arm
            and item["commit"] == baseline["commit"] and item["cohort"] == digest(cfg)
            and item["environment"] == baseline["stages"]["final"]["environment"],
            "wrong task, device, cohort or measurement")
    data = {"reference": baseline["source"], "entry": item, "formal_performance_eligible": False}
    if arm != "origin":
        start = origin(block / "q07" / (stem(task, index) + "origin"))
        data.update(metrics=task_metrics(task, item, baseline, start),
                    diagnostics=explain(item.get("rounds", []), guard=item),
                    start=start["source"])
    receipt = audit_path(block, arm, name)
    require(receipt.resolve() == audit_path(block.resolve(), arm, name) and not receipt.is_symlink(),
            "invalid audit path")
    if not receipt.exists():
        save(receipt, data)
    require(read(receipt) == data, "audit disagrees with previous receipt")
    return {"name": name, "hash": sha(receipt), "source": item["source"], "origin": item["origin"],
            "metrics": data.get("metrics"), "diagnostics": data.get("diagnostics")}


def pair_summary(rows):
    """Descriptive directions only. Each ratio is T_other / T_M from the same task and draw."""
    result = {}
    for arm in ("K", "F"):
        matches = [p for p in rows if p["other"] == arm]
        good = [p for p in matches if p["status"] == "measured"]
        stats = {"planned": len(matches), "not_measured": len(matches)-len(good)}
        for field in ("eight", "final"):
            vs = [p[field] for p in good if p[field] is not None]
            stats[field] = {"n": len(vs), "geomean": geometric_mean(vs) if vs else None,
                            "median": median(vs) if vs else None, "M_faster": sum(v > 1 for v in vs),
                            "equal": sum(v == 1 for v in vs), "M_slower": sum(v < 1 for v in vs)}
        result[arm] = stats
    return result


def sensitivity(main, references, *, exceptions):
    """Repeat absolute call comparison without known incompatible reference geometries, task weighted."""
    rows, skipped = {}, {}
    for x in main:
        key = x["task"]
        ref = references[key]["stages"]["final"]
        require(ref["environment"] == x["environment"] and ref["full_call_us"].keys() == x["full_call_us"].keys(),
                "incomparable shapes")
        excluded = set(exceptions.get(key, []))
        require(excluded < ref["full_call_us"].keys(), "unknown or empty comparison")
        ratios = [ref["full_call_us"][sid] / t for sid, t in x["full_call_us"].items() if sid not in excluded]
        if excluded:
            skipped[key] = sorted(excluded)
        rows[key] = {"n": len(ratios), "vs_v7": geometric_mean(ratios)}
    require(rows and len(main) == len(rows) and len({x["index"] for x in main}) == 1,
            "duplicate or missing draw")
    return {"excluded": skipped, "decides_gate": False, "tasks": rows, "index": main[0]["index"],
            "shapes": sum(r["n"] for r in rows.values()), "vs_v7": geometric_mean(r["vs_v7"] for r in rows.values())}


def assemble(original, hashes, *, core_only, precision=None, root=ROOT):
    """Join externally pinned per-member reports, including failed autonomous starts and stopped arms."""
    from analysis.hip_forge_safety import apply_review

    cfg = cohort()
    keys = sorted(cfg["core"] if core_only else cfg["tasks"])
    block = root.parent / "observations"
    sources, trials, references = [], [], {}
    expected = set()
    for key in keys:
        paths = list(block.glob(f"v7*/{key}/result.json"))
        require(len(paths) == 1, "ambiguous reference")
        ref = references[key] = reference(paths[0].parent, original, cfg)
        for index in range(3):
            for arm in ["origin", *arms(cfg, key, index)]:
                name = stem(key, index) + arm
                expected.add(name)
                path = audit_path(block, arm, name)
                require(sha(path) == hashes.get(name), "stale audit")
                file = read(path)
                item = file["entry"]
                require(file["reference"] == ref["source"] and item["task"] == key and item["arm"] == arm
                        and item["index"] == index and item["source"] == sha(block / "q07" / name / "result.json"),
                        "changed trajectory")
                if arm == "origin":
                    sources.append(item)
                else:
                    require(file["start"] == sources[-1]["source"], "different origin")
                    trials.append(item)
    require(set(hashes) == expected, "unregistered observation")
    data = panel(sources, trials, list(references.values()), core_only=core_only)
    data["stall_totals"] = {key: sum(t.get(key, 0) for t in trials) for key in GUARD_FIELDS}
    data.update(receipts=hashes, measured_pairs=pair_summary(data["paired"]))
    if precision is not None:
        raw = precision["items"]["final"]
        require(raw["report"] == references["reduce_sum_v1"]["stages"]["final"]["report"] and
                raw["fp64_shapes"] == sorted(k for k, s in raw["shapes"].items() if s["static"]["f64"]),
                "wrong precision evidence")
        data["sensitivity"] = [sensitivity([t for t in trials if t["arm"] == "M" and t["index"] == idx],
                                           references, exceptions={"reduce_sum_v1": raw["fp64_shapes"]})
                               for idx in range(3)]
    return apply_review(data, block)
