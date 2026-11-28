"""Independent diagnostics for reasoning budgets and MatMul tile timeouts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from agent import source_campaign
from agent.generation import CONFIG
from agent.source_scoring import receipt
from agent.source_workflow import execute_stage
from optimization.jobs import device_slot
from optimization.study_runtime import checkpoint, model_slot
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(ref):
    path = Path(ref["path"])
    if digest(path) != ref["sha256"]:
        raise ValueError(f"diagnostic input changed: {path}")
    return path


def register(study, dest):
    path = dest / "registration.json"
    if path.exists():
        return read(path)
    task = "residual_rmsnorm_v1"
    base = read(study / (task + ".baseline.json"))
    cap = read(study / "profiles" / task / "capture.stage.json")["result"]
    trials = [dict(seed=s, budget=b) for s, b in [(17, 2048), (17, 4096), (29, 4096), (29, 2048)]]
    matrix = read(study / "search_matrix.json")
    paths = sorted({r["trajectory"] for r in matrix["rows"] if r["task"] == "matmul_bias_silu_v1"})
    by_threads = {}
    for trajectory in paths:
        for i, attempt in enumerate(read(trajectory)["attempts"], 1):
            plan = attempt["plan"]
            if plan["strategy"] != "partial" or plan["tile"] != [32, 32, 32] or plan["threads"] in by_threads:
                continue
            stage = read(Path(trajectory).parent / f"trial-{i}.stage.json")
            args = stage["arguments"]
            by_threads[plan["threads"]] = {"plan": plan, "arguments": args, "candidate": args[args.index("--candidate-id")+1]}
    if set(by_threads) != {64, 128, 256}:
        raise ValueError("missing matched source configuration")
    spec = {"registered_unix": time.time(), "parent_protocol": receipt(study / "protocol.json"),
            "base": {"path": base["evaluation"], "sha256": base["evaluation_sha256"]},
            "profile": {"path": cap["report"], "sha256": cap["report_sha256"]},
            "model_config": receipt(CONFIG), "model_trials": trials, "limits": {"model":1,"patch":1,"profile":0,"pair":4,"wall":1800},
            "shape_trials":[by_threads[n] for n in (128,64,256)], "shape_scope":"full 8-shape evaluation, 240s per attempt",
            "effective_patch":"a distinct device implementation with a passing development correctness receipt",
            "decision":"report per-arm generation, compilation, correctness and seconds per effective patch; two seeds are exploratory"}
    save(path, spec)
    return spec


def run_models(dest, spec):
    base, profile = checked(spec["base"]), checked(spec["profile"])
    config = read(checked(spec["model_config"]))
    rows = []
    for trial in spec["model_trials"]:
        study_root = dest.parent
        checkpoint(study_root)
        checkpoint(dest)
        seed, budget = trial["seed"], trial["budget"]
        ident = f"budget-{digest(dest/'registration.json')[:12]}-{seed}-{budget}"
        cfg = {**config, "model": {**config["model"], "thinking_token_budget":budget}}
        cp = dest / f"model-{budget}.json"
        if not cp.exists():
            save(cp,cfg)
        if cfg != read(cp):
            raise ValueError("supplementary model config changed")
        state = source_campaign.start(ident, baseline=base, profile=profile.parent, config_path=cp, mode="F3",
                                      limits=spec["limits"], matched_actions=True, model_seed=seed, deterministic_stop=True)
        dirpath = source_campaign.location(ident)
        def admission():
            deadline = time.monotonic() + source_campaign.remaining(read(dirpath/"campaign.json"))
            return model_slot(study_root, cfg, deadline, "budget-pilot", seed=seed, budget=budget, campaign=str(dirpath/"campaign.json"))
        if state["status"] == "ready":
            state = source_campaign.resume(ident, model_turn=admission, checkpoint=lambda:checkpoint(study_root))
        req, resp = dirpath/"1/request.json", dirpath/"1/response.json"
        row = {**trial, "campaign":receipt(dirpath/"campaign.json"), "reason":state.get("reason"),
               "outcome":"no_patch", "dispatch":req.exists(), "response":resp.exists(), "effective":False,
               "valid_patch":False, "compile_pass":False, "correctness_pass":False,
               "campaign_seconds":max(0, (dirpath/"campaign.json").stat().st_mtime - state["started"])}
        if req.is_file():
            payload = read(req)
            if payload["seed"] != seed or payload["thinking_token_budget"] != budget or payload["max_tokens"] != 8192:
                raise ValueError("dispatched budget differs")
            payload.pop("thinking_token_budget")
            row["paired_request_sha256"] = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            row["request"] = receipt(req)
        if resp.is_file():
            body = read(resp)
            row.update(response_receipt=receipt(resp),finish_reason=body["choices"][0]["finish_reason"],
                       usage=body.get("usage"), response_seconds=resp.stat().st_mtime-req.stat().st_mtime)
        for turn in state["turns"]:
            action = turn.get("action",{})
            if action.get("child"):
                child = state["candidates"][action["child"]]
                row.update(outcome=child.get("outcome","patch"), valid_patch=True, candidate=action["child"])
                if child.get("evaluation"):
                    report = read(checked(child["evaluation"]))
                    row.update(evaluation=child["evaluation"], compile_pass=report["compile"]["status"]=="passed",
                               correctness_pass=child["valid"], effective=bool(child["valid"] and not child.get("equivalent_to")))
        rows.append(row)
        for other in rows[:-1]:
            if other["seed"]==seed and other.get("paired_request_sha256") != row.get("paired_request_sha256"):
                if other["dispatch"] and row["dispatch"]:
                    raise ValueError("paired model requests differ outside the reasoning budget")
        arms = {}
        for b in sorted({r["budget"] for r in rows}):
            subset=[r for r in rows if r["budget"]==b]
            seconds=sum(r.get("response_seconds",0) for r in subset)
            effective=sum(r["effective"] for r in subset)
            arms[b] = {"trials":len(subset),"valid_patches":sum(r["valid_patch"] for r in subset),
                       "compiled":sum(r["compile_pass"] for r in subset),"correct":sum(r["correctness_pass"] for r in subset),
                       "effective":effective,"known_response_seconds":seconds,
                       "campaign_seconds_per_effective_patch":sum(r["campaign_seconds"] for r in subset)/effective if effective else None,
                       "model_seconds_per_effective_patch":seconds/effective if effective and all(r["response"] for r in subset) else None}
        save(dest/"model-results.json", {"registration":receipt(dest/"registration.json"),"rows":rows,"arms":arms})


def run_shapes(dest, spec):
    rows=[]
    for trial in spec["shape_trials"]:
        checkpoint(dest.parent)
        n=trial["plan"]["threads"]
        work=dest/f"shape-{n}"
        work.mkdir(exist_ok=True)
        success=None
        with device_slot(wait_seconds=900) as slot:
            checkpoint(dest.parent)
            try:
                success, _=execute_stage(work, *trial["arguments"], name="diagnostic", maximum_attempts=1, slot_fd=slot)
            except RuntimeError:
                if not (work/"diagnostic.stage.json").exists():
                    raise
        stage=read(work/"diagnostic.stage.json")
        attempt=stage["attempts"][-1]
        run=ROOT/"reports/evaluations"/attempt["run_id"]
        proc=Path(attempt["directory"])/"evaluate.process.json"
        worker=run/"worker_result.json"
        row={**trial,"stage":receipt(work/"diagnostic.stage.json"),"run_id":attempt["run_id"],
             "process":read(proc) if proc.exists() else None,"last_worker_stage":read(worker)["stage"] if worker.exists() else None,
             "report":receipt(success) if success else None}
        events=run/"shape-events.jsonl"
        if events.is_file():
            row["events"]=receipt(events)
            row["last_shape_event"]=json.loads(events.read_text().splitlines()[-1])
        rows.append(row)
        save(dest/"shape-results.json",{"registration":receipt(dest/"registration.json"),"rows":rows})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("register","models","shapes"))
    cli.add_argument("study",type=Path)
    args=cli.parse_args()
    study=args.study.resolve()
    dest=study/"runtime-improvements"
    dest.mkdir(exist_ok=True)
    with device_slot(dest/(".lock-"+args.operation)):
        if args.operation=="register":
            register(study,dest)
        else:
            spec=read(dest/"registration.json")
            checked(spec["parent_protocol"])
            (run_models if args.operation=="models" else run_shapes)(dest,spec)
