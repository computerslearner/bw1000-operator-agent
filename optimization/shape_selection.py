"""Select a verified fusion implementation using nearby development observations."""
import argparse
import json
import math
import sys
import uuid
from pathlib import Path

import torch

from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from runner.compiler import build_shapes
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.observation import digest, evaluation_report, observation_task
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, make_timed_calls
from runner.worker import save


def distance(first, second):
    return sum(abs(math.log(a) - math.log(b)) for a, b in zip(first, second))


def select(search_report, shape, policy="nearest"):
    candidates = [row for row in search_report["attempts"] if row.get("wall_geomean_us")]
    if not candidates:
        raise ValueError("search report contains no correct, timed candidates")
    options = []
    for row in candidates:
        filename, evaluation, checksum = evaluation_report(row["report"])
        if checksum != row["report_sha256"]:
            raise ValueError("candidate evaluation report changed")
        task, _ = observation_task(evaluation, full=True)
        if task.key != search_report["task"] or evaluation.get("source_candidate_id") != row["candidate_id"]:
            raise ValueError("candidate is not bound to the search task")
        ranked = sorted(evaluation["timing"]["shapes"],
                        key=lambda item: distance(shape, [item[axis] for axis in task.dimensions]))
        nearby = ranked[0]
        if policy == "nearest":
            score = nearby["candidate"]["wall_group_mean_us"]["median_us"]
        elif policy == "weighted3":
            neighbors = ranked[:3]
            weights = [1/max(1e-6,distance(shape,[item[axis] for axis in task.dimensions])) for item in neighbors]
            score = sum(w*math.log(item["candidate"]["wall_group_mean_us"]["median_us"])
                        for w,item in zip(weights,neighbors))/sum(weights)
            score = math.exp(score)
        elif policy == "fixed":
            score = 0 if row["candidate_id"] == search_report["parent_id"] and row["plan"]["threads"] == 128 else 1
            if score != 0:
                continue
        else:
            raise ValueError("unknown dispatch policy")
        options.append((score, row["candidate_id"], row["plan"], str(filename), nearby["shape_id"]))
    return min(options, key=lambda option: (option[0], option[1]))


def validate_selection(path, shape, seed, policy_name="nearest"):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / "results/fusion_search") or path.name != "search.json":
        raise ValueError("selection requires a registered fusion search report")
    observed = json.loads(path.read_bytes())
    adapter = get_task_adapter(observed["task"])
    task = adapter.task
    if len(shape) != len(task.dimensions) or any(not 1 <= value <= 2048 for value in shape):
        raise ValueError("shape does not match the development task dimensions")
    contract, policy = adapter.load_contract("all")
    seen = {tuple(row[axis] for axis in task.dimensions) for row in contract}
    if shape in seen:
        raise ValueError("selection validation requires an unseen development shape")
    import time
    started = time.perf_counter()
    from optimization.registry import resolve_task_component
    selector = resolve_task_component(task.key, "selector")
    score, candidate_id, plan, observation, neighbor = selector(observed, shape, policy_name)
    selection_seconds = time.perf_counter() - started
    directory = ROOT / "reports/shape_selection" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    report = {"task_key": task.key, "shape": list(shape), "seed": seed, "source_candidate_id": candidate_id,
              "status": "running", "development_search": str(path), "development_search_sha256": digest(path),
              "prior_report": observation, "neighbor_shape_id": neighbor, "neighbor_wall_us": score,
              "policy": policy_name, "cold_selection_seconds": selection_seconds, "formal_performance_eligible": False}
    output = directory / "report.json"
    with device_slot(wait_seconds=900):
        inputs = None
        try:
            report["device"] = verify_assigned_device()
            sys.dont_write_bytecode = True
            source_store = CandidateStore()
            candidate = source_store.load(candidate_id, task_key=task.key,
                                          task_hash=source_store.load(observed["parent_id"]).manifest["task_hash"])
            snapshot = directory / "source_bundle"
            entry = candidate.materialize(snapshot)
            row = {"seed":seed, "pattern":"uniform", **dict(zip(task.dimensions, shape))}
            inputs = tuple(value.to("cuda") for value in task.reference.make_inputs(row))
            shape_key = task.shape_key(row)
            kernels, records = build_shapes(entry, [shape_key], {"block":plan["block"], "threads":plan["threads"]},
                                           directory / "generated", source_root=snapshot / "source")
            report["compile"] = records
            with torch.inference_mode():
                tolerance = {key: policy["tolerance"][key] for key in ("atol", "rtol")}
                report["correctness"] = check_call(task, lambda *values: make_timed_calls(
                    task, kernels, row, values, poison_output=True)[1](), inputs, **tolerance)
                if report["correctness"]["status"] != "provisional_pass":
                    raise ValueError("selected implementation failed the unseen shape correctness gate")
                reference, candidate_call = make_timed_calls(task, kernels, row, inputs)
                dispatch = {tuple(shape):candidate_call}
                def selected_call():
                    return dispatch[tuple(row[axis] for axis in task.dimensions)]()
                report["timing"] = benchmark_weekly_pair(reference, selected_call)
            report["status"] = "diagnostic_measured"
        except (ValueError, RuntimeError, OSError) as error:
            report.update(status="failed", reason=str(error)[:1800])
            if inputs is not None:
                try:
                    with torch.inference_mode():
                        fallback = task.reference.reference(*inputs)
                        torch.cuda.synchronize()
                    if not bool(torch.isfinite(fallback).all()):
                        raise ValueError("nonfinite fallback output")
                    report.update(status="fallback_reference", fallback_output_shape=list(fallback.shape))
                except (ValueError, RuntimeError) as fallback_error:
                    report["fallback_error"] = str(fallback_error)[:1200]
        save(output, report)
    return output, report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", required=True)
    parser.add_argument("--shape", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    path, status = validate_selection(args.search, tuple(args.shape), args.seed)
    print(json.dumps({"report": str(path), "status": status}))


if __name__ == "__main__":
    main()
