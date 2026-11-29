"""Registered P2 reasoning-budget experiment and eight-task generation evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from agent import generation, source_campaign
from agent.source_rounds import reported_usage
from agent.source_scoring import receipt
from optimization.jobs import device_slot
from optimization.study_runtime import checkpoint, model_slot
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def read(path):
    return json.loads(Path(path).read_bytes())


def bound(ref):
    path=Path(ref["path"])
    if digest(path)!=ref["sha256"]:
        raise ValueError("P2 bound evidence changed")
    return path


def protocol_path(folder,spec):
    return folder/spec.get("protocol_file","protocol.json")


def register(folder, name="protocol.json", supersedes=None):
    path=folder/name
    if path.exists():
        return read(path)
    baseline=read(folder/"budget-baseline.json")
    profile=read(folder/"budget-profile.json")
    bound(profile)
    bound({"path":baseline["evaluation"],"sha256":baseline["evaluation_sha256"]})
    config=read(generation.CONFIG)
    model=config["model"]
    campaign_config=read(source_campaign.CONFIG)
    for budget in (2048,4096):
        config_path=folder/f"budget-{budget}.json"
        value={**campaign_config,"model":{**model,"thinking_token_budget":budget}}
        if config_path.exists() and read(config_path)!=value:
            raise ValueError("budget configuration already belongs to another registered observation")
        if not config_path.exists():
            save(config_path,value)
    tasks=read(ROOT/"results/research/optimization-v1/protocol.json")["tasks"]
    spec={"schema_version":2,"protocol_file":name,"canonical_context":True,
          "supersedes":receipt(folder/supersedes) if supersedes else None,"registered_unix":time.time(),"purpose":"P2 development generation and repair evaluation",
          "baseline":{"path":baseline["evaluation"],"sha256":baseline["evaluation_sha256"]},
          "profile":profile,"model_config":receipt(generation.CONFIG),
          "budget_configs":{str(b):receipt(folder/f"budget-{b}.json") for b in (2048,4096)},
          "budget_trials":[{"seed":s,"budget":b} for s,b in [(17,2048),(17,4096),(29,4096),(29,2048)]],
          "budget_limits":{"model":1,"patch":1,"profile":0,"pair":4,"wall":1800},
          "effective_patch":"correct candidate with changed exported device code relative to the common baseline",
          "selection_rule":"highest effective-patch rate, then lowest mean known model response seconds, then smaller budget; no effective patches uses the smaller budget as development fallback",
          "tasks":tasks,"generation_seed":17,"generation_attempt_budget":3,
          "output":"python_module","formal_performance_eligible":False}
    save(path,spec)
    return spec


def model_cost(work):
    request,response=work/"request.json",work/"response.json"
    row={"request":receipt(request) if request.exists() else None,
         "response":receipt(response) if response.exists() else None,
         "usage":reported_usage(response) if response.exists() else {},
         "response_seconds":None,"attempt_seconds":None,"request_status":None}
    state=work/"request-state.json"
    if state.exists():
        record=read(state)
        row.update(attempt_seconds=record.get("seconds"),request_status=record.get("status"))
    if response.exists() and request.exists():
        row["response_seconds"]=read(state).get("seconds") if state.exists() else response.stat().st_mtime-request.stat().st_mtime
        try:
            raw=read(response)
            choices=raw.get("choices") if isinstance(raw,dict) else None
            choice=choices[0] if isinstance(choices,list) and choices and isinstance(choices[0],dict) else {}
            row["finish_reason"]=choice.get("finish_reason",raw.get("status")) if isinstance(raw,dict) else None
        except (ValueError,UnicodeDecodeError):
            row["finish_reason"]=None
            row["response_encoding"]="invalid_json"
    return row


def select_budget(rows):
    arms={}
    for budget in (2048,4096):
        selected=[r for r in rows if r["budget"]==budget]
        complete=[r for r in selected if r["cost"]["response_seconds"] is not None]
        seconds=sum(r["cost"]["response_seconds"] for r in complete)
        effective=sum(r["effective_patch"] for r in selected)
        arms[str(budget)]={"trials":len(selected),"valid_patches":sum(r["valid_patch"] for r in selected),
            "compile_passed":sum(r["compile_passed"] for r in selected),
            "correct":sum(r["correct"] for r in selected),"effective_patches":effective,
            "response_seconds":seconds,"unknown_response_calls":len(selected)-len(complete),
            "seconds_per_effective_patch":seconds/effective if effective and len(complete)==len(selected) else None}
    if not any(a["effective_patches"] for a in arms.values()):
        return 2048,arms
    def rank(b):
        a=arms[str(b)]
        return (-a["effective_patches"]/max(1,a["trials"]),
                a["response_seconds"]/a["trials"] if a["trials"] and not a["unknown_response_calls"] else float("inf"),b)
    return min((2048,4096),key=rank),arms


def budget_experiment(folder,spec):
    rows=[]
    baseline=bound(spec["baseline"])
    profile=bound(spec["profile"])
    for trial in spec["budget_trials"]:
        checkpoint(folder)
        seed,budget=trial["seed"],trial["budget"]
        config=bound(spec["budget_configs"][str(budget)])
        ident=f"p2-budget-{digest(protocol_path(folder,spec))[:12]}-{seed}-{budget}"
        source_campaign.start(ident,baseline=baseline,profile=profile.parent,mode="F3",
            config_path=config,limits=spec["budget_limits"],matched_actions=True,model_seed=seed,deterministic_stop=True,canonical_context=spec.get("canonical_context",False))
        work=source_campaign.location(ident)
        def admit():
            remaining=source_campaign.remaining(read(work/"campaign.json"))
            return model_slot(folder,read(config),time.monotonic()+remaining,"feedback",trial=trial,campaign=str(work/"campaign.json"))
        state=source_campaign.resume(ident,model_turn=admit,checkpoint=lambda:checkpoint(folder))
        row={**trial,"campaign":receipt(work/"campaign.json"),"valid_patch":False,"compile_passed":False,
             "correct":False,"effective_patch":False,"reason":state.get("reason"),"cost":model_cost(work/"1")}
        sent=work/"1/request.json"
        if sent.exists():
            payload=read(sent)
            assert payload["thinking_token_budget"]==budget and payload["seed"]==seed
            del payload["thinking_token_budget"]
            row["common_request_sha256"]=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        for turn in state["turns"]:
            action=turn.get("action",{})
            if action.get("child"):
                child=state["candidates"][action["child"]]
                row.update(valid_patch=True,candidate=action["child"])
                if child.get("evaluation"):
                    report=read(bound(child["evaluation"]))
                    row.update(evaluation=child["evaluation"],compile_passed=report["compile"]["status"]=="passed",
                               correct=child["valid"],effective_patch=bool(child["valid"] and not child.get("equivalent_to")))
        token=row["cost"]["usage"].get("reasoning_tokens")
        row["thinking_budget_observed"]=None if token is None else token<=budget
        if token is not None and token>budget:
            raise ValueError("service did not respect the requested thinking budget")
        for old in rows:
            if old["seed"]==seed and row.get("common_request_sha256")!=old.get("common_request_sha256"):
                raise ValueError("budget arms used different initial model contexts")
        rows.append(row)
        chosen,arms=select_budget(rows)
        save(folder/"budget-results.json",{"protocol":receipt(protocol_path(folder,spec)),"rows":rows,
            "arms":arms,"selected_budget":chosen,"complete":len(rows)==len(spec["budget_trials"])})
        print("budget",seed,budget,row["effective_patch"],flush=True)
    return read(folder/"budget-results.json")


def source_evaluation(folder,spec,budget):
    config=read(bound(spec["model_config"]))
    config["model"]={**config["model"],"generation_output":"python_module",
                     "thinking_token_budget":budget,"seed":spec["generation_seed"]}
    config_path=folder/"selected-model.json"
    if config_path.exists() and read(config_path)!=config:
        raise ValueError("selected model configuration changed")
    if not config_path.exists():
        save(config_path,config)
    runs_path=folder/"generation-runs.json"
    runs=read(runs_path) if runs_path.exists() else {}
    for task in spec["tasks"]:
        if task not in runs:
            state=generation.prepare(task,config_path=config_path)
            runs[task]=state["id"]
            save(runs_path,runs)
    rows=[]
    for task in spec["tasks"]:
        checkpoint(folder)
        rid=runs[task]
        path=generation.RUNS/rid/"generation.json"
        state=read(path)
        while True:
            if state["status"]=="provisional_pass" or state["status"]=="model_result_unknown":
                break
            if state["model_calls"]>=spec["generation_attempt_budget"] and state["status"]!="running":
                break
            before=(state["model_calls"],state["status"],state.get("stage"))
            try:
                with model_slot(folder,config,time.monotonic()+900,"generation",task=task,run=rid):
                    state=generation.resume(rid) if state["model_calls"]==0 or state["status"]=="running" else generation.repair(
                        rid,budget=spec["generation_attempt_budget"])
            except (OSError,ValueError,RuntimeError,SyntaxError,KeyError,IndexError,TypeError):
                state=read(path)
                if (state["model_calls"],state["status"],state.get("stage"))==before:
                    raise
            state=read(path)
        attempts=[]
        for attempt in state.get("attempts",[]):
            entry={**attempt,"model_cost":model_cost(Path(attempt["directory"]))}
            stage=Path(attempt["directory"])/"evaluation.stage.json"
            if stage.exists():
                entry["evaluation_stage"]=receipt(stage)
            attempts.append(entry)
        row={"task":task,"generation":receipt(path),"status":state["status"],
             "model_calls":state["model_calls"],"candidate":state.get("candidate"),"error":state.get("error"),
             "evaluation":{"path":state["evaluation"],"sha256":state["evaluation_sha256"]} if state.get("evaluation") else None,
             "attempts":attempts,"first_attempt_correct":bool(attempts and attempts[0]["status"]=="provisional_pass"),
             "final_correct":state["status"]=="provisional_pass"}
        rows.append(row)
        save(folder/"generation-results.json",{"protocol":receipt(protocol_path(folder,spec)),
             "model_config":receipt(config_path),"budget":budget,"rows":rows,
             "complete":len(rows)==len(spec["tasks"]),"first_attempt_correct":sum(r["first_attempt_correct"] for r in rows),
             "final_correct":sum(r["final_correct"] for r in rows)})
        print("generation",task,state["status"],state["model_calls"],flush=True)
    return read(folder/"generation-results.json")


def run(folder,name="protocol.json"):
    spec=read(folder/name)
    bound(spec["baseline"]);bound(spec["profile"]);bound(spec["model_config"])
    budgets=budget_experiment(folder,spec)
    generated=source_evaluation(folder,spec,budgets["selected_budget"])
    save(folder/"summary.json",{"phase":"P2","status":"completed","protocol":receipt(protocol_path(folder,spec)),
        "budget_results":receipt(folder/"budget-results.json"),"generation_results":receipt(folder/"generation-results.json"),
        "selected_thinking_budget":budgets["selected_budget"],"budget_arms":budgets["arms"],
        "tasks":len(generated["rows"]),"first_attempt_correct":generated["first_attempt_correct"],
        "final_correct":generated["final_correct"],"model_calls":sum(r["model_calls"] for r in generated["rows"]),
        "formal_performance_eligible":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("register","run"))
    cli.add_argument("folder",type=Path)
    cli.add_argument("--protocol",default="protocol.json")
    cli.add_argument("--supersedes")
    args=cli.parse_args()
    if Path(args.protocol).name!=args.protocol or args.supersedes and Path(args.supersedes).name!=args.supersedes:
        cli.error("protocol references must be filenames in the study directory")
    folder=args.folder.resolve()
    with device_slot(folder/".study.lock"):
        if args.operation=="register":
            register(folder,args.protocol,args.supersedes)
        else:
            run(folder,args.protocol)
