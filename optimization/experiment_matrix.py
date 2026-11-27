"""Run a reproducible development comparison of fusion search policies."""
import argparse
import json
import uuid
from pathlib import Path

from optimization.fusion_search import TASKS, configurations, search
from runner.contract import ROOT, hash_files
from runner.observation import digest
from runner.worker import save

METHODS = ("random", "grid", "static", "structural", "calibrated")


def matrix_plan(tasks, budgets, seeds, methods, liveness):
    return [{"task": task, "budget": budget, "seed": seed,
             "method": method, "liveness": enabled,
             "available_candidates": len(list(configurations(task)))}
            for task in tasks for budget in budgets for seed in seeds
            for method in methods for enabled in liveness]


def run_matrix(cells):
    directory = ROOT / "results/fusion_search" / "matrices" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    report = directory / "matrix.json"
    source_files = list((ROOT / "optimization").glob("*.py")) + list((ROOT / "analysis").glob("*.py"))
    state = {"scope":"development", "engine_sha256":hash_files(source_files),
             "cells":cells, "outcomes":[], "status":"running"}
    save(report, state)
    try:
        for row in cells:
            if hash_files(source_files) != state["engine_sha256"]:
                raise RuntimeError("optimization engine changed during matrix")
            result = search(row["task"], row["method"], row["budget"],
                            seed=row["seed"], liveness=row["liveness"])
            content = json.loads(result.read_bytes())
            attempts = content["attempts"]
            selected = content["best_for_confirmation"]
            state["outcomes"].append({**row, "search_report":str(result), "search_sha256":digest(result),
                "actual_attempts":len(attempts), "failed_attempts":sum(a["status"] != "provisional_pass" for a in attempts),
                "best_wall_geomean_us":selected.get("wall_geomean_us") if selected else None,
                "early_stop":"candidate_space_exhausted" if len(attempts)<row["budget"] else None})
            save(report, state)
        state["status"]="development_complete"
    finally:
        if state["status"] == "running":
            state["status"] = "interrupted"
        save(report, state)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, nargs="+", required=True)
    parser.add_argument("--budget", choices=(3,16,32,64), type=int, nargs="+", default=[16])
    parser.add_argument("--seed", type=int, nargs="+", default=[17])
    parser.add_argument("--method", choices=METHODS, nargs="+", default=["calibrated"])
    parser.add_argument("--compare-liveness", action="store_true")
    parser.add_argument("--plan", action="store_true", help="show bounded cells without running HCU work")
    args = parser.parse_args()
    cells = matrix_plan(args.task, args.budget, args.seed, args.method,
                        (True,False) if args.compare_liveness else (True,))
    if args.plan:
        print(json.dumps({"scope":"development","cells":cells},indent=2))
    else:
        print(json.dumps({"report":str(run_matrix(cells))}))


if __name__ == "__main__":
    main()
