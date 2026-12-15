"""Pre-register the four-arm experiment and independently generate each study start."""
import argparse
from pathlib import Path

from agent import generation
from agent.generation import read
from agent.matrix_sweep import freeze
from agent.reduce_start import freeze_v2
from agent.source_scoring import bound,receipt
from agent.v2_suite import admitted,finish_generation,service,CONFIG
from analysis.exploration_gate import evaluate
from optimization.exploration_policy import DEVELOPMENT,TARGETS,TAIL
from runner.contract import ROOT,report_run_id
from runner.device import verify_assigned_device


def schedule():
    arms=["fixed","menu","blind","feedback"]
    rows=[]
    for n in range(3):
        for key in DEVELOPMENT:
            i=len(rows)%4
            rows.append(dict(key=key,index=n+1,task=TARGETS[key][0],shape=TARGETS[key][1],
                        arms=arms[i:]+arms[:i],shared=key in TAIL))
    return rows


def prepare(out,development):
    gate=evaluate(development)
    if not gate["development_pass"]:
        raise ValueError("development gate failed")
    plan=read(development/"tail/blind/plan.json")
    for p in plan["code"]:
        bound(p)
    records=[]
    for row in schedule():
        config=ROOT/"configs"/("source_generation_layernorm_v3.json" if row["key"]=="layer"
                              else "source_generation_contract.json")
        records.append(dict(row,config=receipt(config),run=report_run_id()))
    out.mkdir(parents=True,exist_ok=False)
    freeze(out/"plan.json",dict(starts=records,gate=gate,development=str(development),
           release=plan["release"],model=receipt(CONFIG),code=plan["code"]+[receipt(Path(__file__)),
           receipt(ROOT/"agent/study_menu.py"),receipt(ROOT/"agent/study_search.py")],
           budget=dict(generation=3,rounds=3,profiles=2,shared_suffix=2,max_seconds_per_arm=7200),
           fixed=["GROUP","TILE","BK","THREADS"],shared_from="blind",missing_is_win=False,
           criterion="feedback beats retained first and blind by independent paired gates; 2 of 3 per task",
           formal_performance_eligible=False))


def run(out):
    spec=read(out/"plan.json")
    for p in spec["code"]+[spec["model"],spec["release"]]:
        bound(p)
    device=verify_assigned_device()
    freeze(out/"device.json",device)
    for item in spec["starts"]:
        path=out/(item["key"]+"-"+str(item["index"]))
        (path/"admissions").mkdir(parents=True,exist_ok=True)
        config=bound(item["config"])
        run=item["run"]
        file=generation.RUNS/run/"generation.json"
        if not file.exists():
            generation.prepare(item["task"],run_id=run,config_path=config)
        state=read(file)
        if state["task"]!=item["task"] or bound(state["config"])!=config or state["id"]!=run:
            raise ValueError("generation identity changed")
        if (path/"result.json").exists():
            bound(read(path/"result.json")["generation"])
            continue
        if state["status"]=="awaiting_model":
            with service(config,run):
                generation.resume(run,defer_device=True)
        try:
            finish_generation(path,run,device["pci_bus_id"])
        except ValueError as err:
            if not str(err).startswith("undelivered generation:"):
                raise
            freeze(path/"result.json",dict(status="missing",error=str(err),generation=receipt(file)))
            print(path.name,"missing",str(err),flush=True)
            continue
        dest=path/"start"
        if not (dest/"baseline.json").exists():
            with admitted(path,device["pci_bus_id"]):
                freeze_v2(run,dest,item["task"],prepared=True)
        baseline=read(dest/"baseline.json")
        if bound(baseline["generation"])!=file:
            raise ValueError("mismatched baseline")
        freeze(path/"result.json",dict(status="ready",generation=receipt(file),
               baseline=receipt(dest/"baseline.json"),candidate=baseline["candidate"]))
        print(path.name,"ready",baseline["candidate"][:12],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--prepare",type=Path)
    args=cli.parse_args()
    if args.prepare:
        prepare(args.out.resolve(),args.prepare.resolve())
    else:
        run(args.out.resolve())
