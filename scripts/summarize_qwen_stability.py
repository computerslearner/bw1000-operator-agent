"""Recompute the Qwen development readout from portable, allow-listed receipts only."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from optimization.hip_multishape import partition_task_shapes
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.audit_qwen_stability import audit
from scripts.run_qwen_stability import (
    CARD, CPU, MODEL, PCI, ROOT, SPEC, TASKS, check_scan, decisions, digest, read, require, save,
)

ARCHIVE = ROOT / "流程/实施证据/hip_forge_qwen_stability_20261229"


def binding(folder):
    env = read(folder / "environment.json")
    require((env["pci"], env["cpu"], env["card"]) == (PCI, CPU, CARD)
            and env["formal_performance_eligible"] is False
            and env["shape_spec_sha256"] == digest(ROOT / SPEC), "protocol drift")
    d = read(folder / "device-selection.json")
    require({item["runtime_index"] for item in d["observations"]} == set(range(8)), "inventory")
    require(all(len(item["samples"]) >= 5 for item in d["observations"]), "too few samples")
    require(d["selected"]["runtime_index"] == CARD and d["selected"]["pci_bus_id"] == PCI,
            "device mismatch")


def leaf_ids(windows):
    ids = [h for w in windows for h in w["report"]["per_shape_sha256"].values()]
    require(len(ids) == len(set(ids)), "duplicate raw reports")
    return set(ids)


def describe(measured, expected):
    result = {}
    for side in ("parent", "mixed"):
        rows = measured[side]["shapes"]
        require(set(rows) == expected, "partial timing")
        speeds = []
        for item in rows.values():
            ratio = item["pytorch_us"] / item["candidate_us"]
            require(math.isclose(ratio, item["vs_pytorch"], rel_tol=.002), "speedup mismatch")
            speeds.append(item["vs_pytorch"])
        result[side] = {"geomean_vs_pytorch": statistics.geometric_mean(speeds),
                        "ge_1_5": sum(x >= 1.5 for x in speeds), "below_1": sum(x < 1 for x in speeds)}
    return result


def replay_comparison(root, task):
    screen = root / "competition" / task
    confirmation = root / "confirmation" / task
    binding(screen)
    pair, windows = read(screen / "candidates.json"), read(screen / "windows.json")
    rows = task_shapes(task, spec=load_shape_spec(ROOT / SPEC))
    groups = partition_task_shapes(task, rows, custom_splits=pair["parent"]["splits"])
    ids = {rid: [r["shape_id"] for r in group] for rid, group in groups.items()}
    verdict = decisions(windows, ids)
    require(verdict["regimes"] == read(screen / "result.json")["regimes"], "screen mismatch")
    selection = read(confirmation / "selection.json")
    require(selection["screen_sha256"] == digest(screen / "windows.json"), "different screen")
    for side in ("parent", "history"):
        receipt = read(screen / side / "eval_receipt.json")
        require(receipt["candidate_id"] == pair[side]["id"] == selection[side] and
                receipt["status"] == "provisional_pass" and receipt["device_pci"] == PCI, "bad evaluation")
    selected = {r: ids[r] for r, m in verdict["regimes"].items() if m["recommend_history"]}
    changes = selection["changed"]
    require(set(changes).isdisjoint(selection["skipped"]) and
            set(changes) | set(selection["skipped"]) == set(selected) and
            all(selected[r] == s for r, s in changes.items()), "unexpected selection")
    result = read(confirmation / "result.json")
    observed = leaf_ids(windows)
    require(len(observed) == selection["verified_screen_receipts"] == 50, "missing raw reports")
    summary = {"screen": selected, "changed": changes, "status": result["status"]}
    if not changes:
        require(result["status"] == "no_eligible_change", "unverified improvement")
        return summary
    binding(confirmation)
    independent = read(confirmation / "windows.json")
    leaves = leaf_ids(independent)
    require(len(leaves) == result["verified_confirmation_receipts"] == 5 * sum(map(len, changes.values()))
            and observed.isdisjoint(leaves), "confirmation was not independent")
    checked = decisions(independent, changes)
    expect = "confirmed_changes" if checked["whole_task_eligible"] else "retain_parent"
    require(result["status"] == expect and checked["regimes"] == result["regimes"], "confirmation mismatch")
    main = read(confirmation / "main.json")
    require(main["parent"]["id"] == pair["parent"]["id"] != main["mixed"]["id"], "identity drift")
    for spec, expected in (("main", {r["shape_id"] for r in rows}), ("holdout", {"H01", "H02"})):
        measured = read(confirmation / f"{spec}.json")
        for side in ("parent", "mixed"):
            path = confirmation / (("holdout-" if spec == "holdout" else "") + side)
            receipt = read(path / "eval_receipt.json")
            require(receipt["candidate_id"] == measured[side]["id"] and
                    receipt["report_sha256"] == measured[side]["report_sha256"] and
                    receipt["status"] == "provisional_pass" and receipt["device_pci"] == PCI,
                    "unbound full measurement")
        summary[spec] = describe(measured, expected)
    summary["independent_ratios"] = {sid: m["speedups"] for sid, m in
                                     checked["global_assessment"]["shapes"].items()}
    return summary


def repair_readout(root):
    from scripts.run_qwen_repair import TASK, trial_order

    folder = root / "repair" / TASK
    binding(folder)
    ref = read(folder / "baseline.json")
    require(ref["replay"]["diagnostic"] == ref["expected"] and ref["replay"]["stage"] == "gate2_correctness",
            "original failure not reproduced")
    if (folder.parent / "interruption.json").exists():
        stop = read(folder.parent / "interruption.json")
        require((stop["seed"], stop["arm"]) == next(iter(trial_order())) and
                stop["stage"] == "timeout" and stop["model"] == MODEL and
                not (folder / "result.json").exists() and not list(folder.rglob("outcome.json")),
                "inconsistent timeout record")
        return {"status": "timeout", "attempted": 1, "completed": 0, "planned": 6}
    result = read(folder / "result.json")
    require(result["model"] == MODEL and
            [(r["seed"], r["arm"]) for r in result["trials"]] == list(trial_order()), "trial order drift")
    arms = {}
    for arm in ("standard", "mechanism"):
        trials = [r for r in result["trials"] if r["arm"] == arm]
        for t in trials:
            require(t == read(folder / f"seed{t['seed']}" / arm / "outcome.json"), "outcome mismatch")
            require(t["passed"] == (t["stage"] == "verified"), "inconsistent validation outcome")
        arms[arm] = {"passed": sum(t["passed"] for t in trials), "requests": len(trials),
                     "tokens": sum(t["prompt_tokens"] + t["completion_tokens"] for t in trials),
                     "model_seconds": round(sum(t["elapsed_s"] for t in trials), 2)}
    return arms


def summarize(root):
    check_scan(root)
    control = root / "control/reduce_sum_v1"
    binding(control)
    fixed = read(control / "result.json")
    replay = read(root / "repair/reduce_sum_v1/baseline.json")
    diagnostic = read(root / "attribution/reduce_sum_v1/result.json")
    require(fixed["origin"] == replay["archived_response_sha256"] and fixed["model_requests"] == 0
            and fixed["script_sha256"] == digest(ROOT / "scripts/check_qwen_reduce_control.py")
            and fixed["formal_performance_eligible"] is False
            and fixed["result"]["passed"] == (fixed["result"]["stage"] == "verified"),
            "different engineering control")
    require(diagnostic["source_sha256"] == replay["replay"]["source_sha256"]
            and diagnostic["simulation_matches_device"], "unverified attribution")
    return {"engineering_control": fixed["result"]["stage"],"schema": "qwen-stability-v1", "formal_performance_eligible": False,
            "competition": {task: replay_comparison(root, task) for task in TASKS},
            "repair": repair_readout(root),
            "attribution": diagnostic, "pilot_reconciliation": audit()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARCHIVE)
    parser.add_argument("--create", action="store_true", help="create a missing summary, never overwrite")
    args = parser.parse_args()
    summary = summarize(args.root)
    target = args.root / "summary.json"
    if args.create:
        save(target, summary)
    else:
        require(read(target) == summary, "audit differs from saved summary")
    print(json.dumps({"competition": summary["competition"], "repair": summary["repair"]}, indent=2))


if __name__ == "__main__":
    main()
