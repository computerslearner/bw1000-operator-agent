"""Replay search policies on an identical table of BW1000 observations for each task."""
import itertools
import json
import random
from pathlib import Path

from analysis.study_summary import verified
from optimization.fusion_search import profile_features, rank
from optimization.thesis_study import plan, record
from runner.observation import digest
from runner.process import save


def plan_key(variant):
    return json.dumps(variant, sort_keys=True)


def compare(folder):
    spec = plan(folder)
    matrix = record(folder / "search_matrix.json")
    sources = {}
    table = {key:{} for key in spec["spaces"]}
    sweeppath = folder / "matched-table.json"
    sweep = record(sweeppath) if sweeppath.exists() else None
    trajectories = ([sweep] if sweep else []) + matrix["rows"]
    for row in trajectories:
        path = row["trajectory"]
        if path in sources:
            continue
        trial = verified(path, row["trajectory_sha256"])
        sources[path] = row["trajectory_sha256"]
        for index, a in enumerate(trial["attempts"], 1):
            key = plan_key(a["plan"])
            target = table[trial["task"]]
            if key not in target:
                target[key] = {"plan":a["plan"], "candidate_id":a.get("candidate_id"),
                               "wall_geomean_us":a.get("wall_geomean_us"),"seconds":a["attempt_wall_seconds"],
                               "status":a["status"],"trajectory":path,"trial":index,"report_sha256":a.get("report_sha256")}
    results = {}
    for task, space in spec["spaces"].items():
        observations = table[task]
        complete = all(plan_key(config) in observations for config in space)
        result = {"space_size":len(space),"observed":len(observations),"complete_table":complete,"rows":[]}
        results[task] = result
        if not complete:
            continue
        baseline = record(folder/(task+".baseline.json"))
        report = verified(baseline["evaluation"],baseline["evaluation_sha256"])
        axes = ("M","N","K") if "matmul" in task else ("M","N")
        shapes = [[r[k] for k in axes] for r in report["timing"]["shapes"]]
        for live, method, seed in itertools.product(spec["liveness"],spec["methods"],spec["seeds"]):
            pool = []
            for config in space:
                vector,_ = profile_features(task,config,shapes,live)
                pool.append({"plan":config,"vector":vector,"prior":sum(vector)})
            seen = []
            rng = random.Random(seed)
            for i in range(min(max(spec["budgets"]),len(pool))):
                next_choice = rank(pool,seen,method,rng)
                pool.remove(next_choice)
                seen.append({**next_choice,**observations[plan_key(next_choice["plan"])]})
            for budget in spec["budgets"]:
                prefix = seen[:budget]
                passed = [a for a in prefix if a["wall_geomean_us"] is not None]
                best = min(passed,key=lambda a:a["wall_geomean_us"]) if passed else {}
                curve = []
                best_so_far = None
                elapsed = 0.0
                failures = 0
                for index, item in enumerate(prefix, 1):
                    elapsed += item["seconds"]
                    latency = item["wall_geomean_us"]
                    if latency is None:
                        failures += 1
                    elif best_so_far is None or latency < best_so_far:
                        best_so_far = latency
                    curve.append({"attempt":index, "best_us":best_so_far, "failures":failures,
                                  "charged_observation_seconds":elapsed})
                result["rows"].append({"method":method,"seed":seed,"liveness":live,"budget":budget,
                    "attempts":len(prefix),"failures":len(prefix)-len(passed),"exhausted":len(prefix)<budget,
                    "best_candidate":best.get("candidate_id"),"best_plan":best.get("plan"),
                    "best_us":best.get("wall_geomean_us"),"charged_observation_seconds":sum(a["seconds"] for a in prefix),
                    "curve":curve,"ordered_trials":[[a["trajectory"],a["trial"]] for a in prefix]})
        result["pairs"] = []
        for method,seed,budget in itertools.product(spec["methods"],spec["seeds"],spec["budgets"]):
            arms = {r["liveness"]:r for r in result["rows"] if (r["method"],r["seed"],r["budget"])==(method,seed,budget)}
            if method in ("grid","random") and arms[False]["ordered_trials"]!=arms[True]["ordered_trials"]:
                raise ValueError("control method changed under the liveness toggle")
            off,on = arms[False]["best_us"],arms[True]["best_us"]
            result["pairs"].append({"method":method,"seed":seed,"budget":budget,"off_over_on":off/on if off and on else None})
    output={"protocol_sha256":digest(folder/"protocol.json"),"scope":"shared observation replay",
            "selection":"completed MatMul grid with its original 64-observation prefix; otherwise first observed plan in coordinator order",
            "grid_suffix_acquisitions":sweep["new_observations"] if sweep else 0,
            "sources":sources,"tasks":results}
    save(folder/"matched_search.json",output)
    return output


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    compare(cli.parse_args().study.resolve())
