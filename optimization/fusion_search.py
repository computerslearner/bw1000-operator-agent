"""Generate, evaluate and rank audited fusion variants under a bounded attempt budget."""
import argparse
import difflib
import itertools
import json
import math
import random
import time
import uuid
from pathlib import Path

import numpy as np

from agent.source_workflow import command_report, execute_stage
from analysis.fusion_liveness import features
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.observation import digest
from runner.task_registry import get_task_adapter
from runner.worker import save

TASKS = {"residual_rmsnorm_v1": ("retain", "recompute", "writeback"),
         "matmul_bias_silu_v1": ("full", "partial", "separate")}


def configurations(task):
    if task == "residual_rmsnorm_v1":
        for strategy in TASKS[task]:
            for threads in (64, 128, 256):
                for block in ((128, 256, 512, 1024) if strategy == "writeback" else (256,)):
                    yield {"strategy": strategy, "threads": threads, "block": block, "tile": None}
    else:
        for strategy, threads, tm, tn, tk in itertools.product(
                TASKS[task], (64, 128, 256), (16, 32), (16, 32), (8, 16, 32)):
            yield {"strategy": strategy, "threads": threads, "block": 256, "tile": [tm, tn, tk]}


def materialize(store, task, parent, plan):
    entry = parent.manifest["entry"]
    source = parent.files[entry].decode()
    revised = source.replace(f'STRATEGY = "{TASKS[task][0]}"', f'STRATEGY = "{plan["strategy"]}"', 1)
    if plan["tile"]:
        for axis, size in zip("mnk", plan["tile"]):
            revised = revised.replace(f"    tile_{axis} = 16\n", f"    tile_{axis} = {size}\n", 1)
    if revised == source:
        return parent
    patch = "".join(difflib.unified_diff(source.splitlines(keepends=True), revised.splitlines(keepends=True),
                                        fromfile=f"a/{entry}", tofile=f"b/{entry}")).encode()
    return store.apply(task, parent.id, patch)


def profile_features(task, plan, shapes, liveness):
    rows = [features(task, shape, plan["strategy"], tile=plan["tile"], threads=plan["threads"])
            for shape in shapes]
    def mean(items):
        return sum(items) / len(items)
    vector = [mean([row["read_write_bytes"] for row in rows]) / 1e6,
              mean([row["kernel_launches"] for row in rows]),
              math.log1p(mean([row["padded_elements"] for row in rows]))]
    if liveness:
        vector += [mean([row["peak_bytes"].get(layer, 0) for row in rows]) / 1024
                   for layer in ("global_temporary", "shared_logical", "fragment_logical")]
    return vector, rows


def rank(remaining, history, method, rng):
    if method == "grid":
        return remaining[0]
    if method == "random":
        return rng.choice(remaining)
    if method == "structural":
        tested = {row["plan"]["strategy"] for row in history}
        untested = [row for row in remaining if row["plan"]["strategy"] not in tested]
        return min(untested or remaining, key=lambda row: row["prior"])
    observed = [row for row in history if row.get("wall_geomean_us")]
    if method == "calibrated" and len(observed) >= 3:
        x = np.array([[1., *row["vector"]] for row in observed])
        y = np.log([row["wall_geomean_us"] for row in observed])
        coefficients = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.1, x.T @ y)
        return min(remaining, key=lambda row: np.dot([1., *row["vector"]], coefficients))
    return min(remaining, key=lambda row: row["prior"])


def search(task, method, budget, *, seed, liveness=True, directory=None, checkpoint=None, notify=None):
    adapter = get_task_adapter(task)
    rows, _ = adapter.load_contract("all")
    shapes = [[row[axis] for axis in adapter.task.dimensions]
              for row in rows if row["pattern"] == "uniform" and row["seed"] == 2026]
    store = CandidateStore()
    source = ROOT / adapter.default_source
    parent = store.register(task, source.parent, source.name)
    space = []
    for plan in configurations(task):
        vector, estimates = profile_features(task, plan, shapes, liveness)
        space.append({"plan": plan, "vector": vector, "prior": sum(vector), "estimates": estimates})
    rng = random.Random(seed)
    directory = Path(directory) if directory else ROOT / "results/fusion_search" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    state = {"task": task, "method": method, "maximum_attempts": budget, "seed": seed, "liveness": liveness,
             "scope": "development", "parent_id": parent.id, "space_size": len(space), "attempts": []}
    receipt = directory / "search.json"
    if receipt.exists():
        previous = json.loads(receipt.read_bytes())
        if any(previous[k] != state[k] for k in state if k != "attempts"):
            raise ValueError("frozen search identity changed")
        state = previous
    for step in range(min(len(space), budget)):
        prior = state["attempts"][:step]
        choice = rank(space, prior, method, rng)
        space.remove(choice)
        if step < len(state["attempts"]):
            saved = state["attempts"][step]
            if saved["plan"] != choice["plan"]:
                raise ValueError("search replay diverged")
            choice = saved
            if choice["status"] != "started":
                if choice.get("report") and digest(Path(choice["report"])) != choice["report_sha256"]:
                    raise ValueError("search evaluation changed")
                continue
        if checkpoint:
            checkpoint()
        with device_slot(wait_seconds=900) as slot_fd:
            if checkpoint:
                checkpoint()
            if step == len(state["attempts"]):
                state["attempts"].append(choice)
                choice["status"] = "started"
                save(receipt, state)
            if notify:
                notify(step + 1, "evaluating")
            stage_file = directory / f"trial-{step+1}.stage.json"
            if stage_file.is_file():
                stage = json.loads(stage_file.read_bytes())
                prior_attempts = stage.get("attempts", [])
                if len(prior_attempts) == 1 and not stage.get("result"):
                    old = prior_attempts[0]
                    recovered = command_report(old["run_id"], "runner.evaluate") if old.get("run_id") else None
                    if recovered is None:
                        process = Path(old["directory"]) / "evaluate.process.json"
                        info = json.loads(process.read_bytes()) if process.exists() else {}
                        timed_out = info.get("status") == "timed_out"
                        choice.update(status="failed" if timed_out else "interrupted",
                                      error="timed out" if timed_out else "interrupted before the evaluation report",
                                      stage_sha256=digest(stage_file))
                        known = choice.get("attempt_wall_seconds", info.get("seconds"))
                        choice["attempt_wall_seconds"] = known if known is not None else 0
                        choice["cost_known"] = known is not None
                        save(receipt, state)
                        if notify:
                            notify(step + 1, choice["status"])
                        continue
            previous_seconds = choice.get("attempt_wall_seconds", 0)
            started = time.monotonic()
            try:
                plan = choice["plan"]
                candidate = materialize(store, task, parent, plan)
                choice["source_evidence"] = {"manifest":candidate.manifest_sha256,"files":candidate.manifest["files"],
                                             "plan":plan,"model":"registered_template","estimates":"logical"}
                args = ["runner.evaluate", "evaluate", "--task", task, "--candidate-id", candidate.id,
                        "--scope", "all", "--block", str(plan["block"]), "--threads", str(plan["threads"])]
                path, report = execute_stage(directory, *args, name=f"trial-{step+1}",
                                             maximum_attempts=1, slot_fd=slot_fd)
                choice.update(status=report["status"], candidate_id=candidate.id, report=str(path), report_sha256=digest(path))
                if report["status"] == "provisional_pass":
                    measured = report["timing"]["shapes"]
                    if len(measured) != len(shapes):
                        raise ValueError("evaluation coverage differs from search shapes")
                    times = {row["shape_id"]: row["candidate"]["wall_group_mean_us"]["median_us"] for row in measured}
                    if any(not math.isfinite(value) or value <= 0 for value in times.values()):
                        raise ValueError("invalid candidate latencies")
                    choice.update(shape_wall_us=times, wall_geomean_us=math.exp(sum(map(math.log, times.values())) / len(times)))
            except (OSError, ValueError, RuntimeError) as error:
                choice.update(status="failed", error=str(error))
            finally:
                choice["attempt_wall_seconds"] = previous_seconds + (time.monotonic() - started)
                save(receipt, state)
        if notify:
            notify(step + 1, choice["status"])
        if step + 1 < min(state["space_size"], budget):
            time.sleep(1.1)
    passed = [row for row in state["attempts"] if row.get("wall_geomean_us")]
    state["best_for_confirmation"] = min(passed, key=lambda row: row["wall_geomean_us"]) if passed else None
    state["status"] = "development_complete"
    save(receipt, state)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--method", choices=("random", "grid", "static", "structural", "calibrated"), required=True)
    parser.add_argument("--budget", choices=(3, 16, 32, 64), type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--without-liveness", action="store_true")
    args = parser.parse_args()
    report = search(args.task, args.method, args.budget, seed=args.seed, liveness=not args.without_liveness)
    print(json.dumps({"report": str(report)}))


if __name__ == "__main__":
    main()
