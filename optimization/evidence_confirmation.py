"""Evaluation-only independent confirmation after every search/Agent decision ends."""
import argparse, math, os, random, subprocess, sys, time
from pathlib import Path
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save, run_command
from optimization.evidence_evaluator import Evaluator, verify, admit
from optimization.agent_evidence_study import load, geometric


def assess(observation):
    rows=observation.get("shapes",[])
    qualified=bool(observation.get("correctness") and observation.get("qualified") and len(rows)==2)
    ratios=[];thresholds=[]
    for row in rows:
        gate=row.get("windows",[{}])[-1].get("gate",{})
        timing=row.get("timing",{})
        qualified=qualified and row.get("qualified",False) and gate.get("passed",False) and timing.get("stable",False)
        value=timing.get("speedup")
        if value is None or not math.isfinite(value) or value<=0:qualified=False
        else:ratios.append(value)
        thresholds.append(gate.get("minimum_gain",1.))
    score=geometric(ratios) if len(ratios)==2 else None
    threshold=max(thresholds or [1.])
    worst=max([1/r-1 for r in ratios] or [float("inf")])
    return {"qualified":bool(qualified),"geomean_speedup":score,"shape_speedups":ratios,
            "minimum_gain":threshold,"worst_time_regression":worst if math.isfinite(worst) else None,
            "passed":bool(qualified and score>=1+threshold and worst<=.1)}


def agreed(results):
    return len(results)==2 and all(r["passed"] for r in results)


def register(root):
    spec=verify(root);target=root/"confirmation-spec.json"
    if target.exists():return load(target)
    search=load(root/"search-results.json");agent=load(root/"feedback-results.json")
    if len(search["rows"])!=20 or len(agent["rows"])!=16:raise ValueError("all decision trajectories must end before confirmation registration")
    files={root/"protocol.json",root/"search-results.json",root/"feedback-results.json"}
    jobs=[]
    for task,data in spec["tasks"].items():
        visited=set();pairs=[]
        for r in search["rows"]:
            if r["task"]!=task:continue
            path=Path(r["trajectory"]);files.add(path);trajectory=load(path)
            if trajectory["status"]!="completed":raise ValueError("search trajectory incomplete")
            visited.update(x["candidate_id"] for x in trajectory["attempts"])
        rows=[r for r in agent["rows"] if r["task"]==task]
        for r in rows:
            visited.update(x["candidate_id"] for x in r["history"])
            files.add(root/"agents"/task/("seed"+str(r["seed"]))/r["mode"]/"trajectory.json")
        for seed in spec["seeds"]:
            winners={r["mode"]:r["best_for_confirmation"]["candidate_id"] if r["best_for_confirmation"] else None for r in rows if r["seed"]==seed}
            if winners["F2"] and winners["F3"]:pairs.append({"seed":seed,"reference":winners["F2"],"candidate":winners["F3"],"same_source_action":winners["F2"]==winners["F3"]})
        for repeat in [1,2]:
            keys=sorted(visited);random.Random(977+repeat).shuffle(keys)
            jobs.append({"task":task,"repeat":repeat,"candidates":keys,"direct_F2_F3":pairs})
    output={"protocol_sha256":digest(root/"protocol.json"),"code_sha256":digest(Path(__file__)),
            "decision_files":{str(p):digest(p) for p in sorted(files)},"jobs":jobs,"frozen_unix":time.time(),
            "scope":"post-decision evaluation only; all encountered candidates, no data returned to selectors; exactly two independent processes per task",
            "gate":"same frozen 2xA/A, at most2 windows; geometric gain >=max(3%,3*max_drift), worst time regression<=10%, both independent confirmations pass",
            "promotion":False}
    save(target,output);return output


def bound(root):
    verify(root);spec=load(root/"confirmation-spec.json")
    if digest(Path(__file__))!=spec["code_sha256"]:raise ValueError("confirmation source changed")
    for path,checksum in spec["decision_files"].items():
        if digest(Path(path))!=checksum:raise ValueError("decision changed after confirmation registration")
    return spec


def worker(root,index,work):
    from runner.workload_measure import normal_pair
    from runner.workload_protocol import noise_gate
    spec=bound(root);job=spec["jobs"][index];evaluator=Evaluator(root,job["task"],work)
    result={"job":job,"pid":os.getpid(),"started_unix":time.time(),"observations":[],"direct":[],"status":"running"};save(work/"result.json",result)
    for key in job["candidates"]:
        obs,path=evaluator.evaluate(key,work/key)
        result["observations"].append({"candidate_id":key,"path":str(path),"sha256":digest(path),"decision":assess(obs)})
        save(work/"result.json",result)
    import torch
    with torch.inference_mode():
        for pair in job["direct_F2_F3"]:
            row={**pair,"shapes":[]}
            if pair["same_source_action"]:
                row["status"]="identical_action_no_incremental_test"
            else:
                for shape in evaluator.data["shapes"]:
                    values=evaluator.inputs[tuple(shape)]["uniform",2026]
                    left=evaluator.function(pair["reference"],shape);right=evaluator.function(pair["candidate"],shape)
                    base=lambda:left(*values);call=lambda:right(*values);windows=[]
                    for attempt in range(2):
                        controls=[normal_pair(base,base) for _ in range(2)];windows.append({"controls":controls,"gate":noise_gate(controls)})
                        if windows[-1]["gate"]["passed"]:break
                    timing=normal_pair(base,call)
                    row["shapes"].append({"shape":shape,"qualified":windows[-1]["gate"]["passed"] and timing["stable"],"windows":windows,"timing":timing})
                correct=all(load(work/k/"observation.json")["correctness"] for k in (pair["reference"],pair["candidate"]))
                row["decision"]=assess({"shapes":row["shapes"],"correctness":correct,"qualified":all(r["qualified"] for r in row["shapes"])})
            result["direct"].append(row);save(work/"result.json",result)
    result.update(status="completed",finished_unix=time.time());save(work/"result.json",result)


def run(root):
    from optimization.jobs import device_slot
    from runner.device_pool import binding_environment
    spec=register(root);rows=[]
    for index,job in enumerate(spec["jobs"]):
        work=root/"confirmation"/job["task"]/("repeat"+str(job["repeat"]));work.mkdir(parents=True,exist_ok=True)
        receipt=work/"process.json"
        if not receipt.exists():
            if (work/"intent.json").exists():raise ValueError("unresolved confirmation intent")
            save(work/"intent.json",{"index":index,"spec_sha256":digest(root/"confirmation-spec.json"),"unix":time.time()})
            env=binding_environment(load(root/"device-selection.json")["selected"]);env.update(PYTHONPATH=str(ROOT),TILELANG_DISABLE_CACHE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            command=[sys.executable,"-m","optimization.evidence_confirmation",str(root),"--worker",str(index),"--work",str(work)]
            lock=ROOT/"results/source_optimization"/(".card-"+verify(root)["pci"].replace(":","_")+".lock")
            with device_slot(lock,wait_seconds=900):
                admit(root,work);process=run_command(command,work/"process.log",timeout_seconds=900,output_limit_bytes=4*2**20,env=env)
            save(receipt,{**process,"command":command})
        rows.append({"job":job,"process":str(receipt),"result":str(work/"result.json")})
        save(root/"confirmation-results.json",{"rows":rows,"spec_sha256":digest(root/"confirmation-spec.json")})
        print("confirmation",job["task"],job["repeat"],load(receipt)["status"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);cli.add_argument("--worker",type=int);cli.add_argument("--work",type=Path);args=cli.parse_args();root=args.root.resolve()
    if args.worker is None:run(root)
    else:worker(root,args.worker,args.work)
