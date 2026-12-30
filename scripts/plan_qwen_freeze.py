"""Produce an offline design, never a performance sign-off or a new campaign."""
from __future__ import annotations

import argparse
from pathlib import Path

from optimization.candidates import task_contract_hash
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.audit_qwen_deep import ARCHIVE, audit
from scripts.confirm_qwen_stability import HOLDOUT
from scripts.qwen_portfolios import ARMS, PREVIOUS_IDS, STAGES, task_list
from scripts.run_qwen_stability import CARD, CPU, MODEL, PCI, ROOT, SPEC, digest, read, require, save

BANK_HASH = "ad227e7655f37adf4f0696d71c1f96a5e41ad95a421db5f424f85c42320270cd"


def validate_bank(index, results):
    require(index["schema"] == "qwen-source-bank-v1" and index["model"] == MODEL
            and index["performance_measured"] is False and index["formal_performance_eligible"] is False
            and set(index["tasks"]) == set(task_list()) and index["main_spec"] == digest(ROOT / SPEC)
            and index["regression_spec"] == digest(ROOT / HOLDOUT), "wrong inventory")
    ids = set()
    for task, pair in index["tasks"].items():
        expected = {r["shape_id"] for spec in (SPEC, HOLDOUT)
                    for r in task_shapes(task, spec=load_shape_spec(ROOT / spec))}
        contract = task_contract_hash(task, SPEC)
        for arm in ARMS:
            p = pair[arm]
            require(len(p["id"]) == 64 and p["id"] not in ids and p["task_hash"] == contract
                    and set(p["routes"]) == expected and len(expected) == 12, "partial or reused route")
            ids.add(p["id"])
        if task in STAGES:
            stage = results[STAGES[task]]
            require(stage["confirmed"] and pair["candidate"]["id"] == stage["selected_id"],
                    "not independently confirmed")
        elif task in PREVIOUS_IDS:
            require(pair["candidate"]["id"] == PREVIOUS_IDS[task], "previous combination changed")
        else:
            require(pair["origin"] == "v9_final_pass", "unexpected frozen source")
    return len(ids)


def admission(results):
    issues = []
    for task, name in STAGES.items():
        stage = results[name]
        for scope, expected in (("main", 10), ("holdout", 2)):
            arm = stage[scope]["mixed"]
            if arm["n"] != expected or arm["below_1"]:
                issues.append({"task": task, "scope": scope, "below_1": arm["below_1"],
                               "minimum": arm["minimum"]})
    return issues


def plan(root):
    results = audit(root)
    require(results == read(root / "summary.json"), "audit drift")
    require(digest(root / "bank.json") == BANK_HASH, "source inventory drift")
    index = read(root / "bank.json")
    total = validate_bank(index, results)
    order = task_list()
    blocks = []
    for i in range(3):
        cycle = order[i*4:] + order[:i*4]
        blocks.append({"round": i + 1, "tasks": [
            {"task": t, "arm_order": list(ARMS if (j+i) % 2 == 0 else reversed(ARMS))}
            for j, t in enumerate(cycle)]})
    return {
        "schema": "qwen-deep-freeze-design-v1", "status": "design_only",
        "formal_performance_eligible": False, "start_authorized": False,
        "bank_sha256": BANK_HASH, "summary_sha256": digest(root / "summary.json"),
        "scripts": {p.name: digest(p) for p in sorted((ROOT / "scripts").glob("*qwen*.py"))},
        "source_packages": total, "model_origin": MODEL, "new_model_requests": 0,
        "device": {"card": CARD, "pci": PCI, "cpu": CPU, "native_required": True,
                   "min_free_gib": 40, "max_busy_percent": 10, "observations": 5},
        "blocking_observations": admission(results),
        "pending": ["new_blind_registry", "sealed_inputs_and_independent_review",
                    "signed_code_and_protocol", "separate_execution_authorization"],
        "main": {"tasks": 10, "shapes_per_task": 10, "role": "known_regression"},
        "historic_holdout": {"tasks": 10, "shapes_per_task": 2, "role": "known_regression"},
        "new_blind": {"tasks": 10, "shapes_per_task": 2, "role": "primary", "hash": None},
        "schedule": blocks, "paired_controls": 2, "paired_trials": 3,
        "gates": {"max_relative_iqr": .04, "max_aa_drift": .04,
                  "min_gain": .03, "noise_multiplier": 3, "minimum_vs_pytorch": 1.0,
                  "blind_ge_1_5_required": 19, "main_ge_1_5_required": 95,
                  "allow_missing": False, "automatic_retries": 0},
        "aggregate": "geomean of ten equal-weight task geomeans; no partial substitution",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    result = plan(ARCHIVE)
    target = ARCHIVE / "freeze-design.json"
    if args.create:
        save(target, result)
    require(read(target) == result, "design differs from source or audit")
    print(result["status"], result["source_packages"], "packages, blockers:", result["blocking_observations"])
