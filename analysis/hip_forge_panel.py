"""Development-only Q07 reporting with explicit denominators and paired absolute wall times."""
from __future__ import annotations

from collections import Counter
import math
from statistics import geometric_mean, median

from agent.hip_forge_generation import digest
from agent.hip_forge_protocol import arms, cohort
from agent.hip_forge_runtime import check_repeat, read, require, sha
from analysis.hip_forge_evidence import call_times, device, environment, verify_measurement
from analysis.hip_forge_reference import load_contrast
from optimization.shape_registry import task_shapes


def reference(out, original, cfg):
    r = read(out / "result.json")
    key = r["context"]["task_key"]
    device(out / "device-selection.json", cfg["tasks"][key])
    summary = r["initial"]
    ports, ids, history = load_contrast(original, key)
    require(summary["origin"] == "v7_v2_frozen_packages" and not summary["fresh_search"]
            and not summary["new_model_requests"] and summary["historical_search"] == history,
            "expected the frozen-package retest")
    base, stages = None, {}
    for stage in ("initial", "eight", "final"):
        b = summary["receipts"][stage]
        require(ids[stage] == b["candidate_id"] and b["pci"] == cfg["tasks"][key]["pci"],
                "wrong frozen checkpoint")
        raw = verify_measurement(b, ports[stage])
        if base is None:
            base = raw
        else:
            check_repeat(base, raw)
        if stage == "final":
            require((ids["eight"] == ids["final"]) ==
                    (b == summary["receipts"]["eight"]), "duplicate final measurement")
        stages[stage] = {"wall": b["wall"], "full_call_us": call_times(raw), "candidate": ids[stage],
                         "report": b["report_sha256"], "environment": environment(b)}
    return {"task": key, "source": sha(out / "result.json"), "commit": r["context"]["commit"],
            "fresh_search": False, "history": history, "stages": stages}


def ratio(numerator, denominator):
    require(numerator and numerator.keys() == denominator.keys(), "partial geometries")
    require(all(math.isfinite(x) and x > 0 for y in (numerator, denominator) for x in y.values()),
            "invalid time")
    return geometric_mean(numerator[k] / denominator[k] for k in numerator)


def shape_metrics(wall):
    require(wall and all(math.isfinite(x) and x > 0 for x in wall.values()), "invalid full-call ratios")
    worst = min(wall, key=wall.get)
    return {"shapes": len(wall), "geomean": geometric_mean(wall.values()),
            "hit": sum(x >= 1.5 for x in wall.values()), "below": sum(x < 1 for x in wall.values()),
            "slow": sorted(k for k, v in wall.items() if v < 1), "minimum": wall[worst], "worst": worst}


def task_metrics(key, r, ref, init):
    wall, times = r["wall"], r["full_call_us"]
    expected = {x["shape_id"] for x in task_shapes(key)}
    require(expected == set(wall) == set(times) == set(init["full_call_us"]) and len(expected) == 10,
            "expected all ten task shapes")
    require(r["environment"] == ref["stages"]["final"]["environment"] == init["environment"]
            and r["commit"] == ref["commit"] == init["commit"], "different device, input or build")
    if init["origin"] == "C0":
        require(r["eligible"] and init["candidate"] == r["anchor"] and init["initial"] == r["initial"]
                and init["profile_hash"] == r["profile_hash"], "no common generation")
    else:
        require(not r["eligible"] and init["candidate"] == r["candidate"] and init["wall"] == wall,
                "illicit assisted optimization")
    prefix = r.get("prefix_us")
    return {**shape_metrics(wall), "autonomous": init["origin"] == "C0",
            "vs_v7": ratio(ref["stages"]["final"]["full_call_us"], times),
            "vs_initial": ratio(init["full_call_us"], times) if r["eligible"] else None,
            "prefix_vs_v7_8": ratio(ref["stages"]["eight"]["full_call_us"], prefix) if prefix else None,
            "extension": ratio(prefix, times) if prefix else None,
            "released": bool(r.get("release", not r["eligible"])), "rounds": len(r.get("rounds", [])),
            "promotions": sum(x["promote"] for x in r.get("rounds", []))}


def joined(rows, subset, field="wall"):
    return {key + "/" + sid: v for key in sorted(subset) for sid, v in rows[key][field].items()}


def draw(rows, initials, refs, subset):
    if not subset:
        return None
    table = {k: task_metrics(k, rows[k], refs[k], initials[k]) for k in sorted(subset)}
    base = {k: refs[k]["stages"]["final"] for k in subset}
    common = [k for k in subset if table[k]["autonomous"]]
    gaps = sorted(k for k in subset if table[k]["prefix_vs_v7_8"] is None)
    overall = {**shape_metrics(joined(rows, subset)), "tasks": len(table), "by_task": table,
               "vs_v7": geometric_mean(v["vs_v7"] for v in table.values()),
               "v7": shape_metrics(joined(base, subset)), "autonomous": len(common),
               "first": sum(initials[k]["first"] for k in subset),
               "unreleased": sorted(k for k, r in table.items() if not r["released"]),
               "missing_prefix": gaps}
    if not gaps:
        overall.update(prefix=shape_metrics(joined(rows, subset, "prefix")),
                       prefix_vs_v7_8=geometric_mean(t["prefix_vs_v7_8"] for t in table.values()),
                       extension=geometric_mean(t["extension"] for t in table.values()))
    if len(common) == len(table):
        overall["vs_initial"] = geometric_mean(v["vs_initial"] for v in table.values())
    return overall


def distribution(seq):
    seq = list(seq)
    require(seq and all(math.isfinite(v) for v in seq), "incomplete distribution")
    return {"min": min(seq), "median": median(seq), "max": max(seq)}


def compare_pair(complete, other):
    """The signs describe terminal full-call observations only. No inferred significance."""
    if not complete["eligible"] or not other["eligible"]:
        require(not complete["eligible"] and not other["eligible"], "unpaired fallback")
        return {"status": "no_common_C0"}
    require(all(complete[k] == other[k] for k in ("task", "index", "pci", "environment", "cohort",
                "commit", "anchor", "initial", "profile_hash")) and complete["arm"] == "M"
            and other["arm"] in ("F", "K"), "unmatched optimization arms")
    released = complete["release"] and other["release"]
    status = "measured" if released else "unresolved"
    if other["arm"] == "F" and not other.get("plan"):
        require(not other.get("prefix_us") and all(not t.get("action") for t in other["rounds"]),
                "fixed arm executed without a locked plan")
        status = "no_fixed_plan" if released else "unresolved"
    return {"status": status, "final": ratio(other["full_call_us"], complete["full_call_us"]),
            "eight": (ratio(other["prefix_us"], complete["prefix_us"])
                      if complete["prefix_us"] and other["prefix_us"] else None),
            "m_calls": complete["calls"], "other_calls": other["calls"],
            "m_seconds": complete["seconds"], "other_seconds": other["seconds"]}


def mechanism_counts(searches):
    kinds = {}
    for row in searches:
        for r in row.get("rounds", []):
            key = row["arm"] + "/" + r.get("action", "no_proposal")
            stat = kinds.setdefault(key, Counter())
            stat["rounds"] += 1
            stat["generations"] += r["attempts"]
            stat["trials"] += r["submitted"]
            stat["compiled_trials"] += r["compiled_trials"]
            stat["compiled"] += r["compiled"]
            stat["correct"] += r["correct"]
            stat["executed_change"] += bool(r.get("executed"))
            stat["local_gain"] += bool(r.get("local_gains"))
            stat["promote"] += r["promote"]
            stat["retained"] += bool(r["retained"])
            stat["retained_shapes"] += len(r["retained"])
            stat["unchanged_route"] += "unchanged_route" in r.get("reasons", [])
            stat["duplicates"] += "duplicate_device_code" in r.get("reasons", [])
            stat["compiler_or_numeric_failure"] += "repair_exhausted" in r.get("reasons", [])
    return {k: dict(v) for k, v in sorted(kinds.items())}


def resources(rows):
    return {name: sum(r[name] for r in rows) for name in
            ("seconds", "model_seconds", "calls", "tokens", "truncations")}


def panel(origins, searches, references, *, core_only=False):
    cfg = cohort()
    all_tasks = set(cfg["core"] if core_only else cfg["tasks"])
    starts = {(v["task"], v["index"]): v for v in origins}
    trials = {(v["task"], v["index"], v["arm"]): v for v in searches}
    refs = {v["task"]: v for v in references}
    require(len(starts) == len(origins) and set(starts) == {(k, i) for k in all_tasks for i in range(3)}
            and len(trials) == len(searches) and set(trials) ==
            {(k, i, a) for k in all_tasks for i in range(3) for a in arms(cfg, k, i)}
            and len(refs) == len(references) and all_tasks <= refs.keys(), "missing or duplicated panel entry")
    require(all(x["cohort"] == digest(cfg) and not x["formal_performance_eligible"]
                for x in [*origins, *searches]) and len({r["commit"] for r in searches + origins}) == 1,
            "mixed protocols or profiles")
    common = {k for k in all_tasks if all(starts[k, i]["origin"] == "C0" for i in range(3))}
    paired, draws, intersection = [], [], []
    counts = {key: sum(starts[key, i]["origin"] == "C0" for i in range(3)) for key in sorted(all_tasks)}
    for i in range(3):
        a = {k: starts[k, i] for k in all_tasks}
        main = {k: trials[k, i, "M"] for k in all_tasks}
        draws.append(draw(main, a, refs, all_tasks))
        intersection.append(draw(main, a, refs, common))
        for key in cfg["core"]:
            for arm in ("K", "F"):
                other = trials[key, i, arm]
                task_metrics(key, other, refs[key], a[key])
                paired.append({"index": i, "task": key, "other": arm, **compare_pair(main[key], other)})
    stats = {k: distribution(d[k] for d in draws) for k in ("hit", "geomean", "below", "vs_v7", "autonomous")}
    gates = cfg["gates"]
    pass_conditions = None
    if not core_only:
        common_ok = bool(common) and (median(d["vs_v7"] for d in intersection) >= gates["relative_to_frozen"]
                and median(d["below"] - d["v7"]["below"] for d in intersection) <= 0
                and median(d["hit"] for d in intersection) >= 0.9 * 10 * len(common))
        pass_conditions = {
            "available": all(not d["unreleased"] for d in draws),
            "autonomous": stats["autonomous"]["min"] >= gates["autonomous_per_draw"]
                          and min(counts.values()) >= gates["autonomous_per_task"],
            "hits": stats["hit"]["median"] >= gates["hit"],
            "vs_v7": stats["vs_v7"]["median"] >= gates["relative_to_frozen"],
            "below": median(d["below"] - d["v7"]["below"] for d in draws) <= 0,
            "common": common_ok,
            "consistent_arms": all(p["status"] in ("measured", "no_common_C0") for p in paired),
            "no_confirmed_losses": not any(r.get("terminal") == "confirmed_loss" for r in searches),
        }
    return {"commit": origins[0]["commit"], "cohort": digest(cfg), "development_only": True,
            "formal_performance_eligible": False, "core_only": core_only, "initial_counts": counts,
            "common": sorted(common), "common_draws": intersection, "draws": draws, "distribution": stats,
            "paired": paired, "conditions": pass_conditions, "actions": mechanism_counts(searches),
            "generation_cost_once": resources(origins), "search_cost": resources(searches),
            "observed_challenge": not core_only and stats["hit"]["median"] >= gates["challenge"]
                                  and stats["below"]["median"] == 0,
            "meets_development_gates": bool(pass_conditions) and all(pass_conditions.values())}
