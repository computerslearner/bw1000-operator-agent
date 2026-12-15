"""Re-evaluate later turns directly against the retained first turn and blind selection."""
import argparse
from pathlib import Path

from agent.body_search import check
from agent.exploration import context
from agent.generation import read
from agent.matrix_sweep import bind,freeze
from agent.source_scoring import bound,receipt
from analysis.body_results import compare
from analysis.exploration_gate import audit
from optimization.exploration_policy import DEVELOPMENT
from optimization.matrix_exploration import next_parent
from runner.device import verify_assigned_device


def choices(folder,key):
    sources={}
    candidates={}
    graphs={}
    common=None
    for arm in ("feedback","blind"):
        path=folder/key/arm
        plan,history=audit(path,key,arm)
        identity=[plan[k] for k in ("release","device","model","code","base")]
        if common is not None and identity!=common:
            raise ValueError("different starting conditions")
        common=identity
        sources[arm]=receipt(path/"result.json")
        result=read(bound(sources[arm]))
        base=plan["base"]
        shape=plan["shape"]
        release=bound(plan["release"])
        graphs[base]=read(release)["tasks"][plan["task"]]["expected"][shape]
        for h in history:
            if h["phase"]=="timed" and graphs.setdefault(h["candidate"],h["graph"])!=h["graph"]:
                raise ValueError("ambiguous device graph")
        final=result["final"]
        if final!=base:
            if (result["screened"]!=final or compare(result["comparison"],base,final,
                    shape,plan["device"]["pci_bus_id"])["status"]!="gain"):
                raise ValueError("unconfirmed candidate")
        candidates[arm]=final
        if arm=="feedback":
            candidates["first"]=next_parent(base,history[:1],arm)[1]
    return release,sources,candidates,graphs


def run(folder,out,key):
    release,sources,ids,graphs=choices(folder,key)
    t,entry,_,_=context(release,key)
    device=verify_assigned_device()
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"plan.json",dict(sources=sources,candidates=ids,device=device,key=key,
           release=receipt(release),code=receipt(Path(__file__)),formal_performance_eligible=False))
    selected=ids["feedback"]
    pairs={}
    if any(graphs[c]!=graphs[selected] for c in ids.values()):
        bind(t,entry,device,out)
        for cid in dict.fromkeys(ids.values()):
            if cid==entry["final"]:
                continue
            _,data,actual=t.measure(out,"rebuild-"+cid,cid)
            if data["status"]!="provisional_pass" or actual!=(entry["expected"]|{t.target:graphs[cid]}):
                raise ValueError("rebuild changed outputs or dispatch")
    seen={}
    for label in ("first","blind"):
        other=ids[label]
        if graphs[other]==graphs[selected]:
            pairs[label]=dict(status="same_graph")
        else:
            if other not in seen:
                seen[other]=check(t,out/label,other,selected)
            proof=seen[other]
            verdict=compare(proof,other,selected,t.target,device["pci_bus_id"])
            pairs[label]=dict(status=verdict["status"],comparison=proof)
        print(key,label,pairs[label]["status"],flush=True)
    freeze(out/"result.json",dict(plan=receipt(out/"plan.json"),pairs=pairs,
           both=all(v["status"]=="gain" for v in pairs.values()),formal_performance_eligible=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--keys",nargs="+",choices=DEVELOPMENT,default=DEVELOPMENT)
    args=cli.parse_args()
    for key in args.keys:
        run(args.folder.resolve(),args.out.resolve()/key,key)
