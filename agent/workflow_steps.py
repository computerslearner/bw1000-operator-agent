"""Trusted stage adapters; model and device work stays in existing bounded engines."""
import hashlib
import json
import time
from pathlib import Path

from agent.project import register, StageFailed
from agent.source_scoring import bound, receipt
from runner.contract import ROOT
from runner.process import save


def read(ref):
    return json.loads(bound(ref).read_bytes())


@register("artifact",("reference",))
def artifact(inputs, work):
    bound(inputs["reference"])
    return {"artifact":inputs["reference"]}


@register("generate",("task","mode"),("replay","config","repair_budget"))
def generate(inputs, work):
    from agent import generation
    from runner.task_registry import get_task_adapter
    mode=inputs["mode"]
    if mode not in ("model","registered","replay"):raise ValueError("unknown generation mode")
    budget=inputs.get("repair_budget",1)
    if type(budget) is not int or not 1<=budget<=3:raise ValueError("generation budget must be 1..3")
    config=generation.config_for(inputs["task"],mode=mode,config_path=inputs.get("config"))
    replay=None
    if mode=="registered":
        source=ROOT/get_task_adapter(inputs["task"]).default_source
        replay={"entry":source.name,"files":[{"path":source.name,"content":source.read_text()}],
                "build_notes":"registered engineering source","reason":"framework baseline"}
    elif mode=="replay":replay=read(inputs["replay"])
    binding=work/"generation.json"
    if binding.exists():state=json.loads(binding.read_bytes())
    else:
        state=generation.prepare(inputs["task"],config_path=config,replay=replay);save(binding,state)
    save(work/"effects.json",{"_cost_roots":[str(generation.RUNS/state["id"])]})
    try:
        state=generation.resume(state["id"])
    except Exception:
        # Only a recorded known failure may be repaired. Unknown requests stay terminal.
        state=json.loads((generation.RUNS/state["id"]/"generation.json").read_bytes())
        if state["status"] not in ("model_invalid","compile_fail","numeric_fail","failed","preflight_failed","counterexample_fail"):
            raise
    while mode=="model" and state["status"] in ("model_invalid","compile_fail","numeric_fail","failed","preflight_failed","counterexample_fail") and state.get("model_calls",0)<budget:
        state=generation.repair(state["id"],budget=budget)
    save(binding,state)
    if "unknown" in state["status"]:raise RuntimeError("generation result is unresolved")
    if state["status"]!="provisional_pass":raise StageFailed("generation terminal status: "+state["status"])
    evaluation=generation.complete_evaluation(state["id"])
    return {"state":receipt(binding),"_cost_roots":[str(generation.RUNS/state["id"])],"candidate":state["candidate"],
            "evaluation":evaluation,"timing_available":True}



@register("search",("task","baseline","sources","budget"),("method","seed","patience"))
def search(inputs, work):
    from optimization.open_search import run
    from optimization.search_providers import prepare
    items=prepare(inputs["task"],inputs["baseline"],inputs["sources"])
    path=run(work/"search",task=inputs["task"],baseline=inputs["baseline"],proposals=items,budget=inputs["budget"],
             method=inputs.get("method","grid"),seed=inputs.get("seed",17),patience=inputs.get("patience"))
    state=json.loads(path.read_bytes());best=state.get("best_for_confirmation")
    if state["status"]=="completed" and best is None:raise StageFailed("search completed without a correct candidate")
    if state["status"]!="completed":raise RuntimeError("search did not produce a complete result")
    return {"search":receipt(path),"evaluation":best["evaluation"],"candidate":best["candidate_id"],"plan":best["plan"]}


@register("profile",("baseline","shape_id"))
def profile(inputs, work):
    from agent.source_scoring import stage
    from optimization.jobs import device_slot
    base=read(inputs["baseline"]);cid=base["source_candidate_id"]
    state={"spec":{"baseline":inputs["baseline"],"limits":{"wall":600},"cpu_affinity":[16]},"started":time.time()}
    with device_slot(wait_seconds=900) as slot:
        path,value=stage(state,work,"profile","runner.profile",
                         ["--baseline-report",str(bound(inputs["baseline"])),"--shape-id",inputs["shape_id"],"--implementation","candidate"],[cid],slot)
    if value["status"]!="captured":raise StageFailed("profile was not captured")
    return {"profile":receipt(path)}


@register("analyze",("evaluation","plan"),("profile",))
def analyze_step(inputs, work):
    from analysis.lifecycle_evidence import analyze
    from optimization.candidates import CandidateStore
    from runner.task_registry import get_task_adapter
    report=read(inputs["evaluation"]);candidate=CandidateStore().load(report["source_candidate_id"])
    adapter=get_task_adapter(report["task_key"]);profile=None;profile_shape=None
    if inputs.get("profile"):
        path=bound(inputs["profile"]);metadata=json.loads(path.read_bytes());profile=path.parent;profile_shape=metadata["shape"]
    rows=[]
    for measured in report["timing"]["shapes"]:
        shape=[measured[a] for a in adapter.task.dimensions]
        rows.append(analyze(candidate,shape,inputs["plan"],report=report,profile=profile if shape==profile_shape else None))
    target=work/"analysis.json";save(target,{"evaluation":inputs["evaluation"],"shapes":rows})
    return {"analysis":receipt(target)}


@register("campaign",("baseline","mode","limits"),("profile","comparison_profile","config","focus","operator_skill","repair_feedback","repair_first","target_shape","history_record","history_feedback","library_feedback"))
def campaign(inputs, work):
    from agent import source_campaign
    identifier="project-"+hashlib.sha256(str(work).encode()).hexdigest()[:24]
    profile=bound(inputs["profile"]).parent if inputs.get("profile") else None
    kwargs={"baseline":bound(inputs["baseline"]),"profile":profile,"mode":inputs["mode"],"limits":inputs["limits"],
            "focus":inputs.get("focus",""),"canonical_context":True,"deterministic_stop":True}
    if inputs.get("comparison_profile"):
        kwargs["comparison_profile"] = bound(inputs["comparison_profile"]).parent
    for flag in ("operator_skill", "repair_feedback", "repair_first", "target_shape", "history_record", "history_feedback", "library_feedback"):
        if flag in inputs:
            kwargs[flag] = inputs[flag]
    if inputs.get("config"):kwargs["config_path"]=Path(inputs["config"])
    if inputs["mode"]=="F3":kwargs["lifecycle_feedback"]=True
    source_campaign.start(identifier,**kwargs)
    save(work/"campaign.json",{"id":identifier,"location":str(source_campaign.location(identifier)/"campaign.json")})
    save(work/"effects.json",{"_cost_roots":[str(source_campaign.location(identifier))]})
    state=source_campaign.resume(identifier)
    if state["status"]!="stopped" or "unknown" in state.get("reason",""):
        raise RuntimeError("campaign requires attention: "+state.get("reason",state["status"]))
    return {"campaign":receipt(source_campaign.location(identifier)/"campaign.json"),"_cost_roots":[str(source_campaign.location(identifier))],
            "evaluation":state["candidates"][state["best"]]["evaluation"],"candidate":state["best"],
            "model_calls":state["used"]["model"],"reason":state["reason"]}


@register("catalog",("search",),("policy","fixed_key","extra_evaluations"))
def catalog(inputs, work):
    from optimization.runtime_dispatch import freeze
    path=work/"catalog.json"
    freeze(bound(inputs["search"]),path,policy=inputs.get("policy","nearest"),fixed_key=inputs.get("fixed_key"),
           extra_evaluations=inputs.get("extra_evaluations",[]))
    return {"catalog":receipt(path)}


@register("graph",("graph","catalogs","inputs","paths","reference_path","seed","atol","rtol"))
def graph(inputs, work):
    from optimization.runtime_probe import probe
    request={**inputs,"graph":read(inputs["graph"])}
    result=probe(request,work/"runtime")
    return {"runtime":receipt(work/"runtime/result.json"),"report":result["report"],"samples":result["samples"]}


@register("audit",("artifacts",))
def audit(inputs, work):
    for artifact in inputs["artifacts"]:bound(artifact)
    value={"schema_version":1,"status":"engineering_evidence_bound","artifacts":inputs["artifacts"],
           "formal_performance_eligible":False,"promoted":False,
           "remaining":["optimization_strengthening","formal_BW1000_acceptance","independent_L40","external_reproduction"]}
    path=work/"audit.json";save(path,value)
    return {"audit":receipt(path)}


@register("specialize",("catalog","shapes"))
def specialize_step(inputs, work):
    from optimization.runtime_specialization import specialize
    result=specialize(bound(inputs["catalog"]),inputs["shapes"],work/"specialization")
    return {"catalog":result["catalog"],"validation":result["validation"]}
