"""Evaluate clamped fringe loads after, and separately from, the original screen."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.confirm_qwen_stability import measure, verify_windows
from scripts.qwen_edge import FAMILY, OPTIONS, make_edge
from scripts.qwen_wave import OPTIONS as FIRST
from scripts.run_qwen_matrix import (
    PARENT, TASK, choose, compare, evaluate_pair, parent_portfolio, portfolio_for, shape_ids,
)
from scripts.run_qwen_stability import SPEC, check_scan, decisions, digest, engine_for, read, require, save

PROBES = ((1, 1, 1), (31, 65, 4), (17, 33, 5), (65, 129, 31), (32, 32, 32), (65, 63, 67))


def previous_selection(previous, groups):
    """Read main-set receipts only. Do not use holdout metrics to select a route."""
    require(read(previous / "plan.json")["groups"] == shape_ids(groups), "changed scope")
    results = {}
    for name in FIRST:
        p = previous / name
        windows = read(p / "windows.json")
        verify_windows(p, windows, TASK, PARENT, read(p / "main.json")["id"])
        results[name] = decisions(windows, shape_ids(groups))
    selected = choose(results, groups)
    require(selected == read(previous / "selection.json") and FAMILY not in selected,
            "not an unselected fringe")
    if not selected:
        return {}, PARENT
    folder = previous / "confirmation"
    target = read(folder / "main.json")["mixed"]["id"]
    windows = read(folder / "windows.json")
    verify_windows(folder, windows, TASK, PARENT, target)
    selected_groups = shape_ids({k: groups[k] for k in selected})
    if not decisions(windows, selected_groups)["whole_task_eligible"]:
        return {}, PARENT
    return selected, target


def experiment(previous, out):
    engine, rows = engine_for(TASK, out)
    base, groups = parent_portfolio(engine, rows)
    kept, parent_id = previous_selection(previous, groups)
    parent = portfolio_for(base, groups, kept, rows) if kept else base
    require(engine.register_portfolio(parent) == parent_id, "profile binding drift")
    changed = {FAMILY: groups[FAMILY]}
    save(out / "plan.json", {"task": TASK, "parent": parent_id, "kept": kept,
         "groups": shape_ids(changed), "options": list(OPTIONS), "probes": PROBES,
         "script_sha256": digest(Path(__file__)), "kernel_sha256": digest(Path(make_edge.__code__.co_filename)),
         "formal_performance_eligible": False})
    reference = measure(engine, parent, SPEC, out / "parent")
    save(out / "reference.json", reference)
    probes = [{"shape_id": f"D{i}", "values": list(dims)} for i, dims in enumerate(PROBES)]
    results = {}
    for name in OPTIONS:
        print("begin", name, flush=True)
        p = out / name
        p.mkdir()
        candidate = portfolio_for(parent, changed, {FAMILY: name}, rows, make_edge)
        v = candidate.variants[FAMILY]
        gate = engine.validate_generated_c0(task_key=TASK, rows=probes, variant=v, work_dir=p / "probes")
        save(p / "gate.json", {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                               "diagnostic": gate.diagnostic[:400], "source": v.source_sha256})
        if not gate.passed:
            print(name, gate.failed_stage, flush=True)
            continue
        measurement = measure(engine, candidate, SPEC, p / "mixed")
        save(p / "main.json", measurement)
        results[name] = compare(engine, p, parent_id, measurement["id"], shape_ids(changed))
        check_scan(p)
    choice = choose(results, changed)
    save(out / "selection.json", choice)
    print("locked", choice, flush=True)
    confirmed = False
    if choice:
        candidate = portfolio_for(parent, changed, choice, rows, make_edge)
        confirm = out / "confirmation"
        confirm.mkdir()
        ids = shape_ids({family: groups[family] for family in (*kept, *choice)})
        result = evaluate_pair(engine, base, candidate, ids, confirm, holdout=True)
        confirmed = result["whole_task_eligible"]
    save(out / "result.json", {"status": "confirmed" if confirmed else "retain_parent",
         "formal_performance_eligible": False, "selection": choice})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        experiment(args.previous.resolve(), directory)
    finally:
        check_scan(directory)
