"""Run the frozen BW1000 study and retain the original reports for every observation."""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

from agent import source_campaign, source_scoring
from agent.generation import CONFIG
from optimization.fusion_search import configurations, search
from optimization.jobs import device_slot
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


def search_matrix(folder):
    spec = plan(folder)
    cells = list(itertools.product(spec["spaces"], spec["methods"], spec["seeds"], spec["liveness"]))
    random.Random(spec["seeds"][0]).shuffle(cells)
    outcomes = []
    for task, method, seed, liveness in cells:
        name = f"{task}-{method}-{seed}-live{int(liveness)}"
        destination = ROOT / "results/fusion_search" / (folder.name + "-" + name)
        with device_slot(destination / ".study.lock"):
            path = search(task, method, max(spec["budgets"]), seed=seed, liveness=liveness, directory=destination)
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
    with device_slot(wait_seconds=900) as slot:
        p, r = source_scoring.stage({"spec":{"baseline":source_scoring.receipt(path),"limits":{"wall":600}},
                                    "started":time.time()},dest,"capture","runner.profile",args,[baseline["candidate"]],slot)
    if r["status"] != "captured":
        raise ValueError("profile failed for "+task)
    return path, p


def wait_model(spec):
    import urllib.request
    metrics = spec["model"]["base_url"].removesuffix("/v1") + "/metrics"
    while True:
        try:
            with urllib.request.urlopen(metrics,timeout=10) as response:
                counts = [float(l.split()[-1]) for l in response.read().decode().splitlines()
                          if l.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
            if counts and sum(counts) == 0:
                return
        except OSError:
            pass
        time.sleep(30)


def generation_matrix(folder):
    from agent import generation
    spec = plan(folder)
    rows = []
    for task in spec["tasks"]:
        prepared = record(folder/(task+".prepared.json"))
        rid = prepared["id"]
        path = generation.RUNS/rid/"generation.json"
        state = record(path)
        for attempt in range(3):
            if state["status"]=="provisional_pass" or state["model_calls"]>=3:
                break
            wait_model(spec)
            calls = state["model_calls"]
            try:
                state = generation.resume(rid) if calls == 0 else generation.repair(rid)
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
    rows = []
    for task, repeat, mode in cells:
        ident = f"opt-v1-{task}-{repeat}-{mode}"
        baseline, profile = profiles[task]
        state_path = source_campaign.location(ident)/"campaign.json"
        if not state_path.is_file() or record(state_path)["status"] == "ready":
            wait_model(spec)
        source_campaign.start(ident, baseline=baseline, profile=profile.parent if mode in ("F2","F3") else None,
                                      mode=mode, limits=spec["feedback_limits"], matched_actions=True, model_seed=repeat)
        s = source_campaign.resume(ident)
        rows.append({"task":task,"repeat":repeat,"mode":mode,"campaign":str(state_path),
                     "baseline":s["baseline"],"selected":s["best"],"spent":s["used"],"reason":s.get("reason"),
                     "token_usage":[t.get("usage",{}) for t in s["turns"]],
                     "initial_profile":source_scoring.receipt(profile) if mode in ("F2","F3") else None,
                     "profile_shared_acquisition":str(profile.parent) if mode in ("F2","F3") else None})
        save(folder/"feedback_matrix.json",{"expected_cells":len(cells),"rows":rows})
        print(ident, s["reason"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("search","feedback","generation"))
    cli.add_argument("study",type=Path)
    args = cli.parse_args()
    folder = args.study.resolve()
    with device_slot(folder / ("."+args.operation+".lock")):
        {"search":search_matrix,"feedback":feedback_matrix,"generation":generation_matrix}[args.operation](folder)
