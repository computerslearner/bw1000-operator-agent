"""Transfer the final configurations to a new matrix panel without tuning on it."""
import argparse
import math
from pathlib import Path

from agent.generation import read
from agent.inherited_search import ARMS, open_trial
from agent.schedule_search import geometry
from agent.source_scoring import bound, receipt
from agent.v2_suite import admitted
from optimization.device_worker import compile_package, container, run_container
from optimization.inherited_program import MATRIX, build
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save

PANEL = [[128,1536,512],[1536,128,512],[385,769,513],[768,768,768],
         [512,3072,3072],[3072,512,3072]]


def nearest(shape, registered):
    def distance(dims):
        return sum(abs(math.log2(a/b)) for a,b in zip(shape,dims))
    eligible=[k for k,dims in registered.items() if
              tuple(a%32 for a in shape)==tuple(b%32 for b in dims)]
    if not eligible or shape in list(registered.values()):
        raise ValueError("missing stratum or overlapping shape")
    return min(eligible,key=lambda k:distance(registered[k]))


def plan(t):
    if t.task not in MATRIX:
        raise ValueError("matrix only")
    links={geometry(v):nearest(v,t.dims) for v in PANEL}
    arms={name:receipt(t.out/name/"result.json") for name in ARMS}
    routes={}
    for name,proof in arms.items():
        data=read(bound(proof))
        if data["protocol"]!=t.protocol:
            raise ValueError("changed training arm")
        routes[name]={k:data["selected"][key] for k,key in links.items()}
    return dict(links=links,arms=arms,routes=routes,task=t.task,protocol=t.protocol,
                files=[receipt(Path(__file__)),receipt(ROOT/"optimization/matrix_transfer.py"),
                       receipt(ROOT/"tasks"/t.task/"reference.py")],formal_performance_eligible=False)


def run(t,out):
    frozen=read(out/"plan.json")
    if plan(t)!=frozen or (out/"result.json").exists():
        raise ValueError("changed or consumed panel")
    cases={}
    for m,n,k in PANEL:
        key=geometry([m,n,k])
        dimensions=[[m,k],[k,n]]+([[n]] if t.task=="matmul_bias_silu_v1" else [])+[[m,n]]
        cases[key]=dict(key=key,shape=[m,n,k],io=[[v,"float16"] for v in dimensions])
    t.dims={k:v["shape"] for k,v in cases.items()}
    paths={}
    for name,route in frozen["routes"].items():
        cid=build(t,route)
        with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
            paths[name]=compile_package(out/name,t.store.load(cid),t.base,240,slot,cases=cases)
    rows=[]
    for i in range(3):
        folder=out/f"window-{i}"
        target=folder/"output"
        target.mkdir(parents=True)
        order=list(ARMS[i:]+ARMS[:i])
        request=dict(task=t.task,cases=t.dims,names=list(paths),input_id=31217+i,
                     pairs=[["torch",name] for name in order])
        save(folder/"request.json",request)
        with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
            cmd,bind=container(folder,memory="16g")
            for name,p in paths.items():
                bind(p,f"/{name}.json")
            bind(ROOT/"tasks"/t.task,ROOT/"tasks"/t.task)
            bind(folder/"request.json","/request.json")
            bind(target,"/out",readonly=False)
            run_container(folder,cmd+["--cpuset-cpus","16"],["-m","optimization.matrix_transfer"],240,slot)
        proof=receipt(target/"result.json")
        data=read(bound(proof))
        if (data["device"]!=t.base["device"] or data["launch"]!=t.base["launch_binding"]
                or set(data["records"])!=set(cases)
                or data["packages"]!={k:digest(p) for k,p in paths.items()}):
            raise ValueError("transfer binding")
        rows.append(proof)
    results={}
    for key in cases:
        records=[read(bound(p))["records"][key] for p in rows]
        results[key]={}
        for name in ARMS:
            correct=all(r["checks"][name]==["provisional_pass"]*3 for r in records)
            if not correct:
                results[key][name]={"correct":False,"pass":False}
                continue
            measurements=[r["timing"]["torch-"+name] for r in records]
            iqr=[]
            for row in measurements:
                from agent.backend import comparison_summary
                stats=comparison_summary(dict(status="diagnostic_measured",full_shape_ids=[key],
                        timing=dict(shapes=[dict(row,shape_id=key)])))
                iqr.append(stats["max_relative_iqr"])
            pt=[r["wall_speedup"] for r in measurements]
            results[key][name]={"correct":True,"pt":pt,"iqr":iqr,"pass":min(pt)>1.5 and max(iqr)<=.10}
    save(out/"result.json",dict(plan=receipt(out/"plan.json"),windows=rows,shapes=results,
                                formal_performance_eligible=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("action",choices=["freeze",*MATRIX])
    args=cli.parse_args()
    for task in sorted(MATRIX if args.action=="freeze" else [args.action]):
        trial=open_trial(args.root.resolve()/task)
        out=trial.out/"transfer"
        if args.action=="freeze":
            out.mkdir()
            save(out/"plan.json",plan(trial))
        else:
            run(trial,out)
