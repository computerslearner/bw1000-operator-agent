"""Build and independently remeasure only the regimes that passed Qwen screening."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from agent.backend import comparison_summary
from optimization.hip_live_runner import LiveBW1000EvaluatorBackend, _extract_timing_metrics
from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, MultiShapePortfolio, classify_operator_shape,
    partition_task_shapes, register_portfolio_bundle,
)
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.run_qwen_stability import (
    CPU, PCI, ROOT, SPEC, TASKS, check_scan, decisions, digest,
    engine_for, import_bundle, read, require, save,
)

HOLDOUT = "configs/hip_v7_formal_holdout_v1.json"


def verify_windows(folder, windows, task, parent, candidate):
    """Follow each leaf receipt to raw compare/evaluation reports, not just the summary."""
    seen = set()
    for i, window in enumerate(windows):
        reports = window["report"]["per_shape_sha256"]
        require(set(reports) == set(window["summary"]["shapes"]), "receipt shape mismatch")
        source_ids = [parent, parent if i < 2 else candidate]
        for sid, expected in reports.items():
            log = folder / "pairs" / window["label"] / f"compare_{sid}.stdout.log"
            path = Path(json.loads(log.read_text().splitlines()[-1])["report"]).resolve()
            require(path.is_relative_to(ROOT / "reports/comparisons"), "invalid comparison location")
            require(expected not in seen and digest(path) == expected, "comparison hash/reuse")
            seen.add(expected)
            r = read(path)
            require(r["device"]["pci_bus_id"] == PCI and r["cpu_affinity"] == [CPU]
                    and r["status"] == "diagnostic_measured" and r["task_key"] == task
                    and r["shape_selection"] == sid, "wrong comparison context")
            require([a["source_candidate_id"] for a in r["input_reports"]] == source_ids,
                    "comparison candidate drift")
            for ref in r["input_reports"]:
                p = Path(ref["path"]).resolve()
                require(p.is_relative_to(ROOT / "reports/evaluations") and digest(p) == ref["sha256"],
                        "evaluation hash mismatch")
            leaf = comparison_summary({**r, "full_shape_ids": [sid]})["shapes"][sid]
            require(leaf == window["summary"]["shapes"][sid], "measurement drift")
        packed = json.dumps({"label": window["label"], "receipts": reports}, sort_keys=True).encode()
        require(hashlib.sha256(packed).hexdigest() == window["report"]["sha256"], "window digest")
    return len(seen)


def reconstruct(task, entry, store):
    """Read verified source bytes without importing any archived Python module."""
    bundle = store.load(entry["id"], task_key=task, task_hash=entry["contract"])
    info = read(Path(entry["source_run"]) / "trajectory.json")["portfolio"]
    variants = {}
    for rid, v in entry["variants"].items():
        raw = bundle.files[f"kernels/{rid}.hip"]
        if hashlib.sha256(raw).hexdigest() != v["source_sha256"]:
            raw = raw.removesuffix(b"\n")
        require(hashlib.sha256(raw).hexdigest() == v["source_sha256"], "unmatched variant")
        variants[rid] = HIPRegimeVariant(
            regime_id=rid, hip_source=raw.decode(), primitive_id=v["primitive_id"],
            round_index=v["round_index"], launch_spec=HIPLaunchSpec.from_dict(v["launch_spec"]))
    portfolio = MultiShapePortfolio(task_key=task, task_hash=entry["contract"],
        shape_spec_version=info["shape_spec_version"], g0_candidate_id=info["g0_candidate_id"],
        g0_source_py=bundle.files["g0_fallback.py"].decode(), abi=build_task_abi_contract(task, shape_spec=SPEC),
        variants=variants, custom_splits=tuple(entry["splits"]), regime_mode=info["regime_mode"])
    rebuilt = register_portfolio_bundle(store, portfolio, shape_spec=SPEC)
    require(rebuilt.id == entry["id"], "reconstruction changed the candidate")
    return portfolio


def route(portfolio, row):
    rid = classify_operator_shape(portfolio.task_key, row["values"],
                                  custom_splits=portfolio.custom_splits,
                                  regime_mode=portfolio.regime_mode)["regime_id"]
    return portfolio.variants.get(rid) or portfolio.variants["__default__"]


def key(variant):
    return variant.source_sha256, json.dumps(variant.launch_spec.to_dict(), sort_keys=True)


def mix(parent, history, groups, assessment):
    chosen, skipped = {}, {}
    merged = parent
    for rid, rows in groups.items():
        if not assessment["regimes"][rid]["recommend_history"]:
            continue
        options = [route(history, row) for row in rows]
        if len({key(v) for v in options}) > 1:
            skipped[rid] = "multiple historical implementations"
            continue
        if all(key(route(parent, row)) == key(options[0]) for row in rows):
            skipped[rid] = "same implementation"
            continue
        merged = merged.with_variant(replace(options[0], regime_id=rid))
        chosen[rid] = [row["shape_id"] for row in rows]
    for rid, rows in groups.items():
        for row in rows:
            expected = history if rid in chosen else parent
            require(key(route(merged, row)) == key(route(expected, row)), "route drift")
    return merged, chosen, skipped


def select(task, screen, store, rows):
    pair = read(screen / "candidates.json")
    for side in ("parent", "history"):
        require(import_bundle(task, side, store) == pair[side], "changed screen identity")
    windows = read(screen / "windows.json")
    count = verify_windows(screen, windows, task, pair["parent"]["id"], pair["history"]["id"])
    parent, history = [reconstruct(task, pair[side], store) for side in ("parent", "history")]
    groups = partition_task_shapes(task, rows, custom_splits=parent.custom_splits)
    verdict = decisions(windows, {rid: [r["shape_id"] for r in group] for rid, group in groups.items()})
    require(verdict["regimes"] == read(screen / "result.json")["regimes"], "screen verdict drift")
    merged, changes, skipped = mix(parent, history, groups, verdict)
    return parent, merged, {"changed": changes, "skipped": skipped, "verified_screen_receipts": count,
                            "screen_sha256": digest(screen / "windows.json"),
                            "parent": pair["parent"]["id"], "history": pair["history"]["id"]}


def measure(engine, portfolio, spec, out):
    task = portfolio.task_key
    evaluator = engine.evaluator
    if spec != SPEC:
        abi = build_task_abi_contract(task, shape_spec=spec)
        portfolio = replace(portfolio, abi=abi, task_hash=abi.task_hash,
                            shape_spec_version=load_shape_spec(spec)["spec_version"])
        evaluator = LiveBW1000EvaluatorBackend(task_key=task, selected_card=engine.selected_card,
            env=engine.bound_env, shape_spec=spec, cpu_affinity=[CPU])
    bundle = register_portfolio_bundle(engine.store, portfolio, shape_spec=spec)
    report, path = evaluator.run_evaluate_cli(bundle.id, out, check_only=False)
    require(path and report["status"] == "provisional_pass" and report["device"]["pci_bus_id"] == PCI
            and report["source_candidate_id"] == bundle.id, "full evaluation failed")
    metrics = _extract_timing_metrics(report)
    rows = task_shapes(task, spec=load_shape_spec(spec))
    require(set(metrics) == {s["shape_id"] for s in rows}, "partial coverage")
    return {"id": bundle.id, "report_sha256": digest(path),
            "shapes": {r["shape_id"]: {"source": route(portfolio, r).source_sha256,
                       "candidate_us": metrics[r["shape_id"]]["g0_median_us"],
                       "pytorch_us": metrics[r["shape_id"]]["pytorch_median_us"],
                       "vs_pytorch": metrics[r["shape_id"]]["vs_pytorch_speedup"]} for r in rows}}


def confirm(task, screen, out):
    from optimization.candidates import CandidateStore
    rows = task_shapes(task, spec=load_shape_spec(SPEC))
    parent, merged, selection = select(task, screen, CandidateStore(), rows)
    save(out / "selection.json", selection)
    if not selection["changed"]:
        return {"status": "no_eligible_change"}
    engine, _ = engine_for(task, out)
    main = {name: measure(engine, p, SPEC, out / name) for name, p in (("parent", parent), ("mixed", merged))}
    save(out / "main.json", main)
    require(main["parent"]["id"] == selection["parent"] != main["mixed"]["id"], "unexpected main ID")
    ids = [sid for group in selection["changed"].values() for sid in group]
    windows = engine.evaluator.compare_five_windows(
        selection["parent"], main["mixed"]["id"], ids, out / "pairs", invalidate_aa_cache=True)
    save(out / "windows.json", windows)
    count = verify_windows(out, windows, task, selection["parent"], main["mixed"]["id"])
    result = decisions(windows, selection["changed"])
    independent = result["whole_task_eligible"]
    hold = {name: measure(engine, p, HOLDOUT, out / ("holdout-" + name))
            for name, p in (("parent", parent), ("mixed", merged))}
    save(out / "holdout.json", hold)
    return {"status": "confirmed_changes" if independent else "retain_parent",
            "verified_confirmation_receipts": count, "regimes": result["regimes"],
            "global_changed_shapes": result["global_assessment"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = confirm(args.task, args.screen, out)
        save(out / "result.json", {**result, "task": args.task, "formal_performance_eligible": False,
                                   "driver_sha256": digest(Path(__file__))})
        print(args.task, result["status"])
    finally:
        check_scan(out)


if __name__ == "__main__":
    main()
