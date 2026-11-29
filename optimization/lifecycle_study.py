"""P3 source-bound lifecycle observations, matched replay and independent trials."""
import argparse
import hashlib
import inspect
import json
import math
import random
import subprocess
import time
from pathlib import Path

from agent import generation,source_scoring
from analysis.lifecycle_evidence import analyze
from analysis.lifecycle_models import get_model
from analysis.lifetimes import feature_vector
from optimization.candidates import CandidateStore
from optimization.candidate_spaces import configurations
from optimization.jobs import device_slot
from optimization.lifecycle_search import MODES,choose,replay,summarize
from optimization.source_transforms import apply,propose_columns
from optimization.study_runtime import checkpoint
from runner.contract import ROOT
from runner.device import assigned_pci_bus_id
from runner.observation import digest
from runner.process import save
from runner.task_registry import get_task_adapter

CONFIG=ROOT/"configs/lifecycle_study.json"


def read(path):return json.loads(Path(path).read_bytes())
def ref(path):return source_scoring.receipt(Path(path).resolve())


def bound(item):
    path=Path(item["path"])
    if digest(path)!=item["sha256"]:raise ValueError("P3 evidence changed: "+str(path))
    return path


def baseline(folder,task):
    path=folder/(task+".baseline.json")
    if path.exists():state=read(path)
    else:
        adapter=get_task_adapter(task)
        source=ROOT/adapter.default_source
        response={"entry":source.name,"files":[{"path":source.name,"content":source.read_text()}],
                  "build_notes":"P3 registered baseline replay","reason":"zero-model baseline"}
        state=generation.prepare(task,replay=response);save(path,state)
    if state["status"] in ("replay_ready","running"):
        state=generation.resume(state["id"]);save(path,state)
    if state["status"]!="provisional_pass":raise ValueError("P3 baseline failed")
    report=bound({"path":state["evaluation"],"sha256":state["evaluation_sha256"]})
    return state,report


def register(folder,config_path=CONFIG):
    path=folder/"protocol.json"
    if path.exists():return read(path)
    config=read(config_path)
    if config["schema_version"]!="lifecycle-study-v1" or tuple(config["modes"])!=MODES:
        raise ValueError("unsupported P3 experiment")
    store=CandidateStore()
    tasks={}
    for task,options in config["tasks"].items():
        state,report=baseline(folder,task)
        parent=store.load(state["candidate"])
        adapter=get_task_adapter(task)
        rows,_=adapter.load_contract("all")
        selected=[r for r in rows if r["pattern"]=="uniform" and r["seed"]==2026]
        shapes=[[r[a] for a in adapter.task.dimensions] for r in selected]
        items=[]
        model=get_model(task)
        if model is None:raise ValueError("registered model required for controlled feature ablation")
        for plan in configurations(task):
            if options["tiles"] is not None and plan["tile"] not in options["tiles"]:continue
            child,proof=apply(store,task,parent,plan,"storage_strategy")
            estimates=[model.analyze(child,shape,plan) for shape in shapes]
            if any(row is None for row in estimates):raise ValueError("source does not match the frozen static model")
            vectors={}
            for mode in MODES:
                array=[feature_vector(row["base_vector"],row["lifetimes"],mode) for row in estimates]
                vectors[mode]=[sum(x)/len(x) for x in zip(*array)]
            key=hashlib.sha256(json.dumps({"candidate":child.id,"plan":plan},sort_keys=True).encode()).hexdigest()[:16]
            items.append({"key":key,"candidate":child.id,"manifest":child.manifest_sha256,
                "plan":plan,"vectors":vectors,"proof":proof,
                "static_estimates":[{k:v for k,v in row.items() if k!="lifetimes"} for row in estimates]})
        if not items or len({r["key"] for r in items})!=len(items):raise ValueError("empty or duplicate P3 pool")
        tasks[task]={"baseline":ref(report),"parent":parent.id,"task_hash":parent.manifest["task_hash"],
                     "shapes":shapes,"shape_ids":[r["shape_id"] for r in selected],"items":items}
    novel_config=config["novel"]
    old=read(ROOT/novel_config["source_results"])
    old_row=next(r for r in old["rows"] if r["task"]==novel_config["task"])
    if not old_row["final_correct"]:raise ValueError("novel source needs a correct P2 starting point")
    novel={**novel_config,"parent":old_row["candidate"],"baseline":old_row["evaluation"],"items":[]}
    parent=store.load(novel["parent"])
    parent_report=read(bound(novel["baseline"]))
    selected_shape=next(r for r in parent_report["timing"]["shapes"] if r["shape_id"]==novel["profile_shape"])
    dimensions=get_task_adapter(novel["task"]).task.dimensions
    shape=[selected_shape[a] for a in dimensions]
    parent_plan={**parent_report["plan"],"strategy":"source","tile":None}
    evidence=analyze(parent,shape,parent_plan,report=parent_report)
    novel["analysis_proposal"]=propose_columns(parent,evidence,shape,novel["column_tiles"],novel["logical_target_bytes"])
    save(folder/"novel-parent-analysis.json",evidence)
    novel["parent_analysis"]=ref(folder/"novel-parent-analysis.json")
    for tile in novel["column_tiles"]:
        child,proof=apply(store,novel["task"],parent,{},"column_mapping",column_tile=tile)
        novel["items"].append({"key":str(tile),"candidate":child.id,"manifest":child.manifest_sha256,
                              "plan":{**read(bound(novel["baseline"]))["plan"],"strategy":"column_map","tile":None},
                              "proof":proof})
    sources=["analysis/lifetimes.py","analysis/source_lifetimes.py","analysis/lifecycle_models.py",
             "analysis/lifecycle_evidence.py","optimization/source_transforms.py","optimization/lifecycle_search.py",
             "runner/profile.py","agent/source_scoring.py"]
    spec={"schema_version":1,"registered_unix":time.time(),"config":ref(config_path),"settings":config,
          "device_pci_bus_id":assigned_pci_bus_id(),"source_hashes":{n:digest(ROOT/n) for n in sources},
          "selector_sha256":hashlib.sha256(inspect.getsource(choose).encode()).hexdigest(),
          "tasks":tasks,"novel":novel,"model_calls":0,"formal_performance_eligible":False,
          "pilot":ref(folder/"vertical-smoke.json") if (folder/"vertical-smoke.json").exists() else None,
          "scope":"fresh fixed-pool observations plus causal replay and separate independent budgeted trajectories"}
    save(path,spec)
    return spec


def verify(folder,spec):
    bound(spec["config"])
    if spec["device_pci_bus_id"]!=assigned_pci_bus_id():raise ValueError("assigned HCU changed")
    if spec["selector_sha256"]!=hashlib.sha256(inspect.getsource(choose).encode()).hexdigest():
        raise ValueError("registered selection algorithm changed")
    for task,data in spec["tasks"].items():
        bound(data["baseline"])
        if get_task_adapter(task).contract_descriptor()["task_hash"]!=data["task_hash"]:
            raise ValueError("registered task changed")
        for item in data["items"]:
            if CandidateStore().load(item["candidate"]).manifest_sha256!=item["manifest"]:
                raise ValueError("candidate pool changed")


def evaluate(folder,spec,task,item,work,baseline_ref):
    work.mkdir(parents=True,exist_ok=True)
    path=work/"measurement.json"
    identity={"protocol_sha256":digest(folder/"protocol.json"),"key":item["key"],
              "candidate":item["candidate"],"plan":item["plan"]}
    if path.exists():
        row=read(path)
        if any(row[k]!=v for k,v in identity.items()):raise ValueError("measurement identity changed")
        if row.get("evaluation"):bound(row["evaluation"])
        if row.get("analysis"):bound(row["analysis"])
        return row
    checkpoint(folder)
    candidate=CandidateStore().load(item["candidate"])
    if candidate.manifest_sha256!=item["manifest"]:raise ValueError("candidate changed")
    state={"spec":{"baseline":baseline_ref,"limits":{"wall":900},"cpu_affinity":spec["settings"]["cpu_affinity"]},
           "started":time.time()}
    args=["--task",task,"--candidate-id",candidate.id,"--scope","all"]
    for k in ("block","threads"):args+=["--"+k,str(item["plan"][k])]
    row={**identity,"status":"failed","wall_us":None}
    try:
        with device_slot(wait_seconds=900) as slot:
            target,report=source_scoring.stage(state,work,"evaluation","runner.evaluate",args,[candidate.id],slot)
        row.update(status=report["status"],evaluation=ref(target))
        if report["status"]=="provisional_pass":
            shapes=report["timing"]["shapes"]
            if len(shapes)!=len(spec["tasks"][task]["shapes"]):raise ValueError("incomplete shape coverage")
            times={r["shape_id"]:r["candidate"]["wall_group_mean_us"]["median_us"] for r in shapes}
            if any(not math.isfinite(x) or x<=0 for x in times.values()):raise ValueError("invalid timing")
            row.update(wall_us=math.exp(sum(map(math.log,times.values()))/len(times)),shape_wall_us=times)
            evidence=[]
            for shape in spec["tasks"][task]["shapes"]:
                evidence.append(analyze(candidate,shape,item["plan"],report=report))
            save(work/"analysis.json",{"candidate":candidate.id,"shapes":evidence})
            row["analysis"]=ref(work/"analysis.json")
    except (OSError,RuntimeError,ValueError) as error:
        row.update(status="failed",wall_us=None,error=type(error).__name__+": "+str(error)[:1800])
    processes=[{"receipt":ref(p),**read(p)} for p in sorted(work.glob("evaluation-*/**/process.json"))]
    row.update(processes=processes,process_seconds=sum(p.get("seconds",0) for p in processes),
               compilation_cache_hit=not any("/compile-" in p["receipt"]["path"] for p in processes),
               process_cost_known=bool(processes) or not (work/"evaluation.stage.json").exists())
    save(path,row)
    return row


def observation(row,path):
    return {k:row.get(k) for k in ("key","candidate","status","wall_us","process_seconds","process_cost_known")} | {"measurement":ref(path)}


def collect_pool(folder,spec):
    queue=[(task,item) for task,data in spec["tasks"].items() for item in data["items"]]
    random.Random(spec["settings"]["order_seed"]).shuffle(queue)
    output={task:{} for task in spec["tasks"]}
    for task,item in queue:
        checkpoint(folder)
        work=folder/"pool"/task/item["key"]
        row=evaluate(folder,spec,task,item,work,spec["tasks"][task]["baseline"])
        output[task][item["key"]]=observation(row,work/"measurement.json")
        save(folder/"pool-results.json",{"protocol":ref(folder/"protocol.json"),"tasks":output,
            "complete":sum(map(len,output.values()))==len(queue)})
        print("pool",task,item["key"],row["status"],flush=True)
    return output


def replay_modes(folder,spec,observed):
    rows=[]
    for task,data in spec["tasks"].items():
        valid=[r for r in observed[task].values() if r["wall_us"] is not None]
        oracle=min(valid,key=lambda r:r["wall_us"]) if valid else None
        for seed in spec["settings"]["seeds"]:
            for mode in MODES:
                trajectory=replay(data["items"],observed[task],mode,max(spec["settings"]["replay_budgets"]),seed)
                for budget in spec["settings"]["replay_budgets"]:
                    prefix=summarize(trajectory["history"][:budget],budget)
                    ratio=prefix["best"]["wall_us"]/oracle["wall_us"] if oracle and prefix["best"] else None
                    rows.append({"task":task,"mode":mode,"seed":seed,"budget":budget,**prefix,
                        "oracle_key":oracle["key"] if oracle else None,"best_over_pool_best":ratio,
                        "missed_pool_best":bool(oracle and oracle["key"] not in {r["key"] for r in prefix["history"]})})
    result={"protocol":ref(folder/"protocol.json"),"scope":"causal replay on the same observed table; no extra physical search",
            "rows":rows,"hard_filtered_candidates":0,"physical_pool_attempts":sum(map(len,observed.values())),
            "physical_pool_process_seconds":sum(r["process_seconds"] for group in observed.values() for r in group.values()),
            "unknown_pool_process_costs":sum(not r["process_cost_known"] for group in observed.values() for r in group.values())}
    save(folder/"replay-results.json",result)
    return result


def independent(folder,spec):
    settings=spec["settings"];seed=settings["independent_seed"];budget=settings["independent_budget"]
    path=folder/"independent-results.json"
    groups={task+"/"+mode:[] for task in spec["tasks"] for mode in MODES}
    if path.exists():
        old=read(path)
        bound(old["protocol"])
        if old["protocol"]["sha256"]!=digest(folder/"protocol.json"):raise ValueError("independent protocol changed")
        groups=old["histories"]
        for history in groups.values():
            for row in history:bound(row["measurement"])
    for step in range(budget):
        order=[(task,mode) for task in spec["tasks"] for mode in MODES]
        random.Random(settings["order_seed"]+step).shuffle(order)
        for task,mode in order:
            checkpoint(folder)
            history=groups[task+"/"+mode]
            if len(history)>step:continue
            item=choose(spec["tasks"][task]["items"],history,mode,seed)
            if item is None:continue
            work=folder/"independent"/task/mode/f"step-{step+1}"
            row=evaluate(folder,spec,task,item,work,spec["tasks"][task]["baseline"])
            history.append(observation(row,work/"measurement.json"))
            save(path,{"protocol":ref(folder/"protocol.json"),"seed":seed,"budget":budget,
                       "histories":groups,"complete":False})
            print("independent",step+1,task,mode,row["status"],flush=True)
    rows=[{"task":task,"mode":mode,"seed":seed,**summarize(groups[task+"/"+mode],budget)}
          for task in spec["tasks"] for mode in MODES]
    result={"protocol":ref(folder/"protocol.json"),"seed":seed,"budget":budget,"histories":groups,
            "rows":rows,"complete":all(len(h)==min(budget,len(spec["tasks"][key.split("/")[0]]["items"])) for key,h in groups.items()),
            "physical_attempts":sum(map(len,groups.values())),
            "physical_process_seconds":sum(row["process_seconds"] for h in groups.values() for row in h),
            "unknown_process_costs":sum(not row["process_cost_known"] for h in groups.values() for row in h)}
    save(path,result)
    return result


def capture(folder,spec,label,task,cid,baseline_ref,shape_id,counters=False):
    work=folder/"profiles"/label
    work.mkdir(parents=True,exist_ok=True)
    args=["--baseline-report",str(bound(baseline_ref)),"--shape-id",shape_id,"--implementation","candidate"]
    if counters:args.append("--counter-probe")
    state={"spec":{"baseline":baseline_ref,"limits":{"wall":600},"cpu_affinity":spec["settings"]["cpu_affinity"]},"started":time.time()}
    try:
        with device_slot(wait_seconds=900) as slot:
            path,metadata=source_scoring.stage(state,work,"capture","runner.profile",args,[cid],slot)
        return {"label":label,"task":task,"candidate":cid,"shape_id":shape_id,"counter_probe":counters,
                "status":metadata["status"],"metadata":ref(path)}
    except (OSError,RuntimeError,ValueError) as error:
        return {"label":label,"task":task,"candidate":cid,"shape_id":shape_id,"counter_probe":counters,
                "status":"failed","error":str(error)}


def profiles(folder,spec):
    rows=[]
    counter=spec["settings"]["counter_probe"]
    for task,data in spec["tasks"].items():
        rows.append(capture(folder,spec,"registered-"+task,task,data["parent"],data["baseline"],"D07"))
    novel=spec["novel"]
    rows.append(capture(folder,spec,"novel-parent",novel["task"],novel["parent"],novel["baseline"],novel["profile_shape"]))
    data=spec["tasks"][counter["task"]]
    rows.append(capture(folder,spec,"pmc-probe",counter["task"],data["parent"],data["baseline"],counter["shape"],True))
    help_result=subprocess.run(["/opt/dtk/bin/hipprof","--help"],capture_output=True,text=True,timeout=10)
    (folder/"hipprof-help.txt").write_text(help_result.stdout+help_result.stderr)
    probe=rows[-1]
    raw=[]
    if probe.get("metadata"):
        metadata=read(bound(probe["metadata"]))
        import csv
        for name,checksum in metadata.get("counter_probe",{}).get("artifacts",{}).items():
            path=Path(probe["metadata"]["path"]).parent/name
            if digest(path)!=checksum:raise ValueError("counter artifact changed")
            try:
                with path.open(errors="replace") as stream:header=next(csv.reader(stream),[])
            except (ValueError,OSError):header=[]
            raw.append({"artifact":ref(path),"header":header})
    result={"rows":rows,"pmc_advertised":"--pmc" in help_result.stdout,"help":ref(folder/"hipprof-help.txt"),
        "counter_artifacts":raw,"validated_hardware_fields":{"bandwidth":None,"occupancy":None,"private_register_liveness":None},
        "reason":"PMC artifacts require validated units and exact candidate attribution before use as hardware facts"}
    save(folder/"profile-results.json",result)
    return result


def novel_sources(folder,spec):
    data=spec["novel"];task=data["task"]
    rows=[]
    for item in data["items"]:
        checkpoint(folder)
        work=folder/"novel"/item["key"]
        row=evaluate(folder,spec,task,item,work,data["baseline"])
        rows.append(row)
        save(folder/"novel-results.json",{"protocol":ref(folder/"protocol.json"),"rows":rows,"complete":False})
    valid=[r for r in rows if r["wall_us"] is not None]
    screen=None
    if valid:
        best=min(valid,key=lambda r:r["wall_us"])
        work=folder/"novel-screen";work.mkdir(exist_ok=True)
        state={"spec":{"baseline":data["baseline"],"limits":{"wall":600},"cpu_affinity":spec["settings"]["cpu_affinity"]},"started":time.time(),
               "candidates":{data["parent"]:{"evaluation":data["baseline"]},best["candidate"]:{"evaluation":best["evaluation"]}}}
        try:
            with device_slot(wait_seconds=900) as slot:
                proof,summary=source_scoring.pair(state,work,"screen",data["parent"],best["candidate"],slot)
            screen={"evaluation":proof,"summary":summary,"best_key":best["key"],"status":"diagnostic_measured"}
        except (OSError,ValueError,RuntimeError) as error:
            screen={"best_key":best["key"],"status":"failed","error":str(error)}
    result={"protocol":ref(folder/"protocol.json"),"parent":data["parent"],"rows":rows,"complete":True,
            "screen":screen,"analysis_proposal":data["analysis_proposal"],"recommended_tile":data["analysis_proposal"]["recommended_tile"],"promoted":False,"meaning":"whole-shape paired screening; no self-control or independent promotion confirmation"}
    save(folder/"novel-results.json",result)
    return result


def diagnostics(folder,spec,pool,replayed,physical):
    calibration=[];unknown=[]
    for task,items in pool.items():
        for row in items.values():
            data=read(bound(row["measurement"]))
            if not data.get("analysis"):continue
            report=read(bound(data["analysis"]))
            for shape in report["shapes"]:
                if shape.get("calibration"):calibration.append({"task":task,"key":row["key"],"shape":shape["shape"],**shape["calibration"]})
                unknown.append({"task":task,"key":row["key"],"shape":shape["shape"],"coverage":shape["coverage"],
                                "unobserved":shape["compiled_graph"]["unknown"]})
    wrong=[{k:r[k] for k in ("task","mode","seed","budget","best_over_pool_best","oracle_key")}
           for r in replayed["rows"] if r["missed_pool_best"]]
    save(folder/"analysis-diagnostics.json",{"protocol":ref(folder/"protocol.json"),"calibration":calibration,
        "unknown_fields":unknown,"missed_best_cases":wrong,"hard_filtered_candidates":0,
        "scope":"ranking misses on the same table; independently measured groups may also differ because of device variation"})


def run(folder):
    spec=read(folder/"protocol.json");verify(folder,spec)
    captured=profiles(folder,spec)
    pool=collect_pool(folder,spec)
    replayed=replay_modes(folder,spec,pool)
    physical=independent(folder,spec)
    novel=novel_sources(folder,spec)
    diagnostics(folder,spec,pool,replayed,physical)
    assert physical["complete"] and novel["complete"]
    save(folder/"summary.json",{"phase":"P3","status":"completed","protocol":ref(folder/"protocol.json"),
        "pool_attempts":sum(map(len,pool.values())),"replay_rows":len(replayed["rows"]),
        "independent_attempts":physical["physical_attempts"],"novel_candidates":len(novel["rows"]),
        "correct_novel_candidates":sum(r["status"]=="provisional_pass" for r in novel["rows"]),
        "profiles":ref(folder/"profile-results.json"),"replay":ref(folder/"replay-results.json"),
        "independent":ref(folder/"independent-results.json"),"novel":ref(folder/"novel-results.json"),
        "diagnostics":ref(folder/"analysis-diagnostics.json"),"model_calls":0,"formal_performance_eligible":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("register","run"))
    cli.add_argument("folder",type=Path)
    args=cli.parse_args();folder=args.folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    with device_slot(folder/".study.lock"):
        (register if args.operation=="register" else run)(folder)
