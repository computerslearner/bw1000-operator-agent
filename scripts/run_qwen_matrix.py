"""Fixed-budget regime selection, with independent confirmation on BW1000."""
from __future__ import annotations

import argparse
from pathlib import Path

from optimization.hip_multishape import partition_task_shapes
from scripts.confirm_qwen_stability import HOLDOUT, key, measure, mix, reconstruct, route, verify_windows
from scripts.qwen_wave import FAMILIES, OPTIONS, make_variant
from scripts.run_qwen_stability import (
    ROOT, SPEC, check_scan, decisions, digest, engine_for, import_bundle, read, require, save,
)

TASK = "matmul_v1"
PREVIOUS = Path("/home/ubuntu/tmp/hip-forge-qwen-stability-20261229/runs")
PARENT = "a2e69037f48e3050431907e8c34f3c2236f3a6e17382ed4ef21c10f12b41cdec"
MAIN_HASH = "6dc1588011a9a7cb5230c457fc1b27c2906c81826a3bc4c74f1488216ef331a4"
SCREEN_HASH = "792c428eb2bc60ee0391552fdcaa579646a20781a2b1ffb816e97ce1fab81878"


def shape_ids(groups):
    return {rid: [r["shape_id"] for r in rows] for rid, rows in groups.items()}


def need_work(groups, metrics):
    require(set(metrics) == {r["shape_id"] for rows in groups.values() for r in rows},
            "incomplete parent coverage")
    return {rid: rows for rid, rows in groups.items() if rid in FAMILIES and
            any(metrics[r["shape_id"]]["vs_pytorch"] < 1.5 for r in rows)}


def parent_portfolio(engine, rows):
    main = PREVIOUS / "confirmation" / TASK / "main.json"
    screen = PREVIOUS / "competition" / TASK / "windows.json"
    require(digest(main) == MAIN_HASH and digest(screen) == SCREEN_HASH, "wrong historical screen")
    previous = read(main)["mixed"]
    pair = [reconstruct(TASK, import_bundle(TASK, side, engine.store), engine.store)
            for side in ("parent", "history")]
    groups = partition_task_shapes(TASK, rows, custom_splits=pair[0].custom_splits)
    parent, _, _ = mix(*pair, groups, decisions(read(screen), shape_ids(groups)))
    require(engine.register_portfolio(parent) == previous["id"] == PARENT, "wrong parent")
    return parent, need_work(groups, previous["shapes"])


def choose(results, families):
    """Maximise the worst observed ratio within each qualified family; ties keep order."""
    picked = {}
    for rid in families:
        scores = {}
        for name, verdict in results.items():
            group = verdict["regimes"][rid]
            if group["recommend_history"]:
                scores[name] = min(min(v["speedups"]) for v in group["shapes"].values())
        if scores:
            picked[rid] = max(scores, key=scores.get)
    return picked


def compare(engine, out, parent_id, candidate_id, groups):
    require(parent_id != candidate_id, "self comparison")
    ids = [s for values in groups.values() for s in values]
    windows = engine.evaluator.compare_five_windows(parent_id, candidate_id, ids, out / "pairs",
                                                     invalidate_aa_cache=True)
    n = verify_windows(out, windows, engine.task_key, parent_id, candidate_id)
    require(n == 5 * len(ids), "incomplete windows")
    save(out / "windows.json", windows)
    verdict = decisions(windows, groups)
    save(out / "verdict.json", verdict)
    print(out.name, "verified", n, "qualified",
          [k for k, v in verdict["regimes"].items() if v["recommend_history"]], flush=True)
    return verdict


def portfolio_for(parent, groups, choices, rows, factory=make_variant):
    candidate = parent
    for family, name in choices.items():
        candidate = candidate.with_variant(factory(name, family))
    wanted = {row["shape_id"] for family in choices for row in groups[family]}
    actual = {r["shape_id"] for r in rows if key(route(parent, r)) != key(route(candidate, r))}
    require(actual == wanted and actual, "unintended change scope")
    return candidate


def evaluate_pair(engine, parent, candidate, groups, out, *, holdout=False):
    main = {k: measure(engine, p, SPEC, out / k) for k, p in (("parent", parent), ("mixed", candidate))}
    save(out / "main.json", main)
    result = compare(engine, out, main["parent"]["id"], main["mixed"]["id"], groups)
    if holdout:
        observed = {k: measure(engine, p, HOLDOUT, out / ("holdout-" + k))
                    for k, p in (("parent", parent), ("mixed", candidate))}
        save(out / "holdout.json", observed)
    return result


def screen_task(out):
    engine, rows = engine_for(TASK, out)
    parent, groups = parent_portfolio(engine, rows)
    require(groups, "no weak family")
    save(out / "plan.json", {"task": TASK, "parent": PARENT, "groups": shape_ids(groups),
         "options": OPTIONS, "main_sha256": MAIN_HASH, "screen_sha256": SCREEN_HASH,
         "script_sha256": digest(Path(__file__)), "kernel_sha256": digest(ROOT / "scripts/qwen_wave.py"),
         "formal_performance_eligible": False})
    reference = measure(engine, parent, SPEC, out / "parent")
    save(out / "reference.json", reference)
    results = {}
    for name in OPTIONS:
        print("begin", name, flush=True)
        folder = out / name
        folder.mkdir()
        candidate = portfolio_for(parent, groups, dict.fromkeys(groups, name), rows)
        measured = measure(engine, candidate, SPEC, folder / "mixed")
        save(folder / "main.json", measured)
        results[name] = compare(engine, folder, reference["id"], measured["id"], shape_ids(groups))
        check_scan(folder)
    selection = choose(results, groups)
    save(out / "selection.json", selection)
    print("locked", selection, flush=True)
    if selection:
        final = portfolio_for(parent, groups, selection, rows)
        confirm = out / "confirmation"
        confirm.mkdir()
        changed = shape_ids({rid: groups[rid] for rid in selection})
        verdict = evaluate_pair(engine, parent, final, changed, confirm, holdout=True)
        approved = verdict["whole_task_eligible"]
    else:
        approved = False
    save(out / "result.json", {"status": "confirmed" if approved else "retain_parent",
         "formal_performance_eligible": False, "selection": selection})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        screen_task(out)
    finally:
        check_scan(out)


if __name__ == "__main__":
    main()
