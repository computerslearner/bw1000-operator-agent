"""Run the frozen BW1000 study and retain the original reports for every observation."""
import argparse
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from agent import source_campaign, source_scoring
from agent.generation import CONFIG
from optimization.fusion_search import configurations, search
from optimization.jobs import device_slot, receipt_result
from optimization import study_runtime as runtime
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def read(path):
    return Path(path).read_bytes()


def record(path):
    return json.loads(read(path))


def plan(folder):
    protocol = record(folder / "protocol.json")
    if digest(CONFIG) != protocol["model_config_sha256"]:
        raise ValueError("model configuration differs from study")
    for key, binding in protocol["baselines"].items():
        if digest(ROOT / binding["source"]) != binding["sha256"]:
            raise ValueError("registered source changed for " + key)
        task = ROOT / "tasks" / key
        for name, field in (("reference.py","reference_sha256"), ("cases.json","contract_sha256"),
                            ("tolerance_record.json","tolerance_sha256")):
            if digest(task / name) != binding[field]:
                raise ValueError("registered task changed for " + key)
    for task, space in protocol["spaces"].items():
        if list(configurations(task)) != space:
            raise ValueError("search space changed")
    return protocol


def published_prefix(path, cells, keys):
    rows = record(path)["rows"] if path.exists() else []
    if [tuple(row[k] for k in keys) for row in rows] != cells[:len(rows)]:
        raise ValueError("published matrix is not a prefix of the frozen experiment")
    return rows


def search_matrix(folder):
    spec = plan(folder)
    cells = list(itertools.product(spec["spaces"], spec["methods"], spec["seeds"], spec["liveness"]))
    random.Random(spec["seeds"][0]).shuffle(cells)
    matrix = folder / "search_matrix.json"
    keys = ("task", "method", "seed", "liveness", "budget")
    outcomes = published_prefix(matrix, [(*cell, budget) for cell in cells for budget in spec["budgets"]], keys)
    if len(outcomes) % len(spec["budgets"]):
        raise ValueError("incomplete published trajectory")
    for row in outcomes:
        if digest(Path(row["trajectory"])) != row["trajectory_sha256"]:
            raise ValueError("published search trajectory changed")
    for task, method, seed, liveness in cells[len(outcomes) // len(spec["budgets"]):]:
        runtime.checkpoint(folder)
        name = f"{task}-{method}-{seed}-live{int(liveness)}"
        destination = ROOT / "results/fusion_search" / (folder.name + "-" + name)
        def notify(number, phase):
            runtime.progress(folder, "search", phase, task=task, method=method, seed=seed, liveness=liveness,
                             attempt=number, target=min(len(spec["spaces"][task]), max(spec["budgets"])),
                             receipt=str(destination / f"trial-{number}.stage.json"))
        with device_slot(destination / ".study.lock"):
            path = search(task, method, max(spec["budgets"]), seed=seed, liveness=liveness, directory=destination,
                          checkpoint=lambda: runtime.checkpoint(folder), notify=notify)
        result = record(path)
        for budget in spec["budgets"]:
            attempts = result["attempts"][:budget]
            successful = [a for a in attempts if a.get("wall_geomean_us")]
            best = min(successful, key=lambda a:a["wall_geomean_us"]) if successful else {}
            costs = sum(a["attempt_wall_seconds"] for a in attempts)
            outcomes.append({"task":task, "method":method, "budget":budget, "seed":seed, "liveness":liveness,
                             "attempts":len(attempts), "exhausted":len(attempts)<budget,
                             "failures":len(attempts)-len(successful), "attempt_seconds":costs,
                             "best_candidate":best.get("candidate_id"),"best_plan":best.get("plan"),
                             "best_wall_geomean_us":best.get("wall_geomean_us"),"trajectory":str(path),
                             "trajectory_sha256":digest(path)})
        save(folder/"search_matrix.json",{"expected_cells":len(cells)*len(spec["budgets"]),"rows":outcomes})
        print(name, len(outcomes), flush=True)


def baseline_profile(folder, task, spec):
    baseline = record(folder / (task + ".baseline.json"))
    path = Path(baseline["evaluation"])
    if digest(path) != baseline["evaluation_sha256"]:
        raise ValueError("baseline changed")
    dest = folder / "profiles" / task
    dest.mkdir(parents=True,exist_ok=True)
    args = ["--baseline-report",str(path),"--shape-id",spec["profile_shape_id"],"--implementation","candidate"]
    stage_path = dest / "capture.stage.json"
    checkpoint = record(stage_path) if stage_path.is_file() else {}
    if checkpoint.get("result"):
        saved, data = receipt_result(checkpoint["result"])
        if (data["baseline_sha256"] != baseline["evaluation_sha256"] or data["task_key"] != task
                or data["shape_id"] != spec["profile_shape_id"] or data["implementation"] != "candidate"
                or data["status"] != "captured"):
            raise ValueError("completed capture differs from registered source and shape")
        return path, saved
    with device_slot(wait_seconds=900) as slot:
        p, r = source_scoring.stage({"spec":{"baseline":source_scoring.receipt(path),"limits":{"wall":600}},
                                    "started":time.time()},dest,"capture","runner.profile",args,[baseline["candidate"]],slot)
    if r["status"] != "captured":
        raise ValueError("profile failed for "+task)
    return path, p


def generation_matrix(folder):
    from agent import generation
    spec = plan(folder)
    matrix_path = folder / "generation_matrix.json"
    rows = record(matrix_path)["rows"] if matrix_path.exists() else []
    if [r["task"] for r in rows] != spec["tasks"][:len(rows)]:
        raise ValueError("generation matrix does not match registered task order")
    for row in rows:
        outcome = record(row["generation"])
        if (digest(Path(row["generation"])) != row["sha256"] or outcome["status"] != row["status"]
                or outcome["task"] != row["task"] or outcome["model_calls"] != row["model_calls"]):
            raise ValueError("published generation state changed")
        if outcome["status"] != "provisional_pass" and outcome["model_calls"] < 3:
            raise ValueError("published generation stopped before terminal budget; inspect its receipt")
    for task in spec["tasks"][len(rows):]:
        runtime.checkpoint(folder)
        prepared = record(folder/(task+".prepared.json"))
        rid = prepared["id"]
        path = generation.RUNS/rid/"generation.json"
        state = record(path)
        for attempt in range(3):
            if state["status"]=="provisional_pass" or state["model_calls"]>=3:
                break
            calls = state["model_calls"]
            try:
                with runtime.model_slot(folder, spec, time.monotonic() + spec["model"]["timeout_seconds"],
                                        "generation", task=task):
                    state = generation.resume(rid) if calls == 0 else generation.repair(rid)
            except runtime.AdmissionExpired:
                raise
            except (OSError,ValueError,RuntimeError) as exc:
                state = record(path)
                if state["model_calls"] == calls:
                    print(task,str(exc),flush=True)
                    break
        rows.append({"task":task,"status":state["status"],"model_calls":state["model_calls"],
                     "generation":str(path),"sha256":digest(path)})
        save(folder/"generation_matrix.json",{"expected":len(spec["tasks"]),"rows":rows})
        print(task,state["status"],flush=True)


def feedback_matrix(folder):
    spec = plan(folder)
    profiles = {t:baseline_profile(folder,t,spec) for t in spec["tasks"]}
    cells = list(itertools.product(spec["tasks"],spec["seeds"],spec["feedback_modes"]))
    random.Random(spec["seeds"][0]).shuffle(cells)
    rows = published_prefix(folder / "feedback_matrix.json", cells, ("task", "repeat", "mode"))
    for row in rows:
        previous = record(row["campaign"])
        if (previous["status"] != "stopped" or previous["best"] != row["selected"]
                or previous["used"] != row["spent"] or previous["id"] != Path(row["campaign"]).parent.name
                or previous["task"] != row["task"] or previous["spec"].get("model_seed") != row["repeat"]
                or previous["spec"]["mode"] != row["mode"] or previous["baseline"] != row["baseline"]
                or ("campaign_sha256" in row and row["campaign_sha256"] != digest(Path(row["campaign"])))):
            raise ValueError("published feedback campaign changed")
    for task, repeat, mode in cells[len(rows):]:
        runtime.checkpoint(folder)
        prefix = spec.get("campaign_prefix", "opt-v1" if folder.name == "optimization-v1" else folder.name)
        ident = f"{prefix}-{task}-{repeat}-{mode}"
        baseline, profile = profiles[task]
        state_path = source_campaign.location(ident)/"campaign.json"
        def model_turn():
            remaining = source_campaign.remaining(record(state_path))
            return runtime.model_slot(folder, spec, time.monotonic() + remaining, "feedback",
                                      task=task, mode=mode, seed=repeat, campaign=str(state_path))
        source_campaign.start(ident, baseline=baseline, profile=profile.parent if mode in ("F2","F3") else None,
                              mode=mode, limits=spec["feedback_limits"], matched_actions=True, model_seed=repeat,
                              deterministic_stop=spec.get("deterministic_stop", False))
        s = source_campaign.resume(ident, model_turn=model_turn, checkpoint=lambda: runtime.checkpoint(folder))
        rows.append({"task":task,"repeat":repeat,"mode":mode,"campaign":str(state_path),"campaign_sha256":digest(state_path),
                     "baseline":s["baseline"],"selected":s["best"],"spent":s["used"],"reason":s.get("reason"),
                     "token_usage":[t.get("usage",{}) for t in s["turns"]],
                     "initial_profile":source_scoring.receipt(profile) if mode in ("F2","F3") else None,
                     "profile_shared_acquisition":str(profile.parent) if mode in ("F2","F3") else None})
        save(folder/"feedback_matrix.json",{"expected_cells":len(cells),"rows":rows})
        print(ident, s["reason"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("search","feedback","generation","pause","resume","status"))
    cli.add_argument("study",type=Path)
    cli.add_argument("--worker", choices=("search","feedback","generation"), action="append",
                     help="workers to restart with resume (default: workers that reached a pause checkpoint)")
    args = cli.parse_args()
    if args.worker and args.operation != "resume":
        cli.error("--worker is only valid with resume")
    folder = args.study.resolve()
    if args.operation == "pause":
        (folder / ".pause-requested").touch()
    elif args.operation == "resume":
        ops = runtime.status(folder)["operations"]
        selected = list(dict.fromkeys(args.worker or [k for k,v in ops.items() if v.get("phase") == "paused"]))
        (folder / ".pause-requested").unlink(missing_ok=True)
        workers = [subprocess.Popen([sys.executable,"-m","optimization.thesis_study",op,str(folder)]) for op in selected]
        codes = [worker.wait() for worker in workers]
        if any(codes):
            raise SystemExit(1)
    elif args.operation == "status":
        print(json.dumps(runtime.status(folder), ensure_ascii=False, indent=2))
    else:
        with device_slot(folder / ("." + args.operation + ".lock")):
            try:
                runtime.checkpoint(folder)
                {"search": search_matrix, "feedback": feedback_matrix, "generation": generation_matrix}[args.operation](folder)
                runtime.progress(folder, args.operation, "complete")
            except runtime.StudyPaused:
                runtime.progress(folder, args.operation, "paused")
                print("Paused at a checkpoint", flush=True)
