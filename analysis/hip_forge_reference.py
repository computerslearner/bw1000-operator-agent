"""Remeasure archived v7(v2) Qwen executable portfolios on the current controlled rack."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

from agent.hip_forge_runtime import evaluate, read, require, sha
from optimization.candidates import CandidateStore
from optimization.hip_geometry_routing import verify_routes
from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, initialize_portfolio_from_generated_hip, synthesize_candidate_files,
)
from optimization.hip_safe_baseline import SPEC
from optimization.hip_seed_extractor import build_task_abi_contract
from scripts.hip_v7_qwen_baseline import contracts, prior_folders, PROTOCOL_SHA


def portfolio(bundle, key):
    raw = bundle.files["hip_portfolio_config.py"].decode()
    meta = ast.literal_eval(raw.split("PORTFOLIO_META = ", 1)[1])
    abi = build_task_abi_contract(key, shape_spec=SPEC)
    require(meta["task_key"] == key and meta["task_hash"] == abi.task_hash
            and meta["g0_candidate_id"] == "generated_c0_from_scratch" and meta["regime_mode"] == "prior",
            "unrecognized baseline")
    variants = {rid: HIPRegimeVariant(
        rid, bundle.files[v["hip_file"]].decode(), HIPLaunchSpec.from_dict(v["launch_spec"]),
        v["primitive_id"], "archived", v["round_index"]) for rid, v in meta["variants"].items()}
    initial = initialize_portfolio_from_generated_hip(key, abi, variants["__default__"], shape_spec=SPEC)
    restored = replace(initial, variants=variants, custom_splits=tuple(meta["custom_splits"]))
    require(synthesize_candidate_files(restored) == bundle.files, "frozen candidate drift")
    return restored


def frozen_ids(base, key):
    record = base / "protocol_record.json"
    require(sha(record) == PROTOCOL_SHA, "v7 protocol changed")
    tasks = contracts(read(record))
    path = prior_folders(base / "results/formal_runs/qwen38_prior", tasks)[key]
    run = read(path / "trajectory.json")
    require(run["plan"]["task_key"] == key and run["plan"]["arm"] == "full_isa_pmc"
            and run["plan"]["regime_mode"] == "prior" and run["generation"]["status"] == "passed"
            and read(path / "audit.json")["verdict"] == "PASS", "invalid archived run")
    final = run["final_eval"]
    ids = {"initial": final["g0_bundle_id"], "eight": final["final_bundle_id"], "final": final["final_bundle_id"]}
    for stage, sub in (("initial", "round-0/g0-eval"), ("final", "final/final-eval")):
        receipt = read(path / sub / "eval_receipt.json")
        report = base / receipt["report_path"]
        require(sha(report) == receipt["report_sha256"] and
                read(report)["source_candidate_id"] == receipt["candidate_id"] == ids[stage],
                "archived report mismatch")
    if len(run["rounds"]) > 8:
        # At this checkpoint each extended trajectory had already made its only split.
        j = max(r["round"] for r in run["rounds"][:8] if any(t.get("kept") for t in r["attempts"]))
        candidates = list((path / f"round-{j}").glob("*/confirm*/ensure_cand_eval/eval_receipt.json"))
        require(len(candidates) == 1, "ambiguous round-eight checkpoint")
        evidence = read(candidates[0])
        require(sha(base / evidence["report_path"]) == evidence["report_sha256"], "prefix proof changed")
        ids["eight"] = evidence["candidate_id"]
    return ids, {"trajectory": sha(path / "trajectory.json"), "rounds": len(run["rounds"]),
                 "requests": run["cost_ledger"]["total_requests"], "original_pci": run["plan"]["device_pci"]}


def load_contrast(base, key):
    ids, evidence = frozen_ids(base, key)
    store = CandidateStore(base / "results/source_candidates")
    expected = build_task_abi_contract(key, shape_spec=SPEC).task_hash
    items = {stage: portfolio(store.load(ident, task_key=key, task_hash=expected), key)
             for stage, ident in ids.items()}
    require(items["eight"].custom_splits == items["final"].custom_splits
            and max(v.round_index for v in items["eight"].variants.values()) <= 8, "late split or mutation")
    return items, ids, evidence


def remeasure(engine, base: Path, out: Path):
    """Only the comparison worker receives access to original portfolios."""
    items, ids, evidence = load_contrast(base, engine.task_key)
    results = {}
    for stage in ("initial", "eight", "final"):
        if stage == "final" and ids["final"] == ids["eight"]:
            results["final"] = results["eight"]
            break
        previous = read(results["initial"]["report"]) if results else None
        receipt, status = evaluate(engine, items[stage], out / stage, reference=previous)
        require(status.passed and receipt["candidate_id"] == ids[stage], "unsuccessful v7 replay")
        verify_routes(items[stage], read(receipt["report"]))
        results[stage] = receipt
    return {"origin": "v7_v2_frozen_packages", "new_model_requests": 0,
            "receipts": results, "historical_search": evidence, "fresh_search": False}
