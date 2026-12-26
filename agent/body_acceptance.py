"""Freeze the combined delivery and repeat full calls without further search."""
import argparse
import ast
import difflib
from pathlib import Path

from agent.generation import read
from agent.inherited_search import LABELS, checked_pair, open_trial, timing
from agent.source_scoring import bound, receipt
from agent.v2_suite import admitted
from analysis.body_replay import check_dispatch
from analysis.body_results import verify
from optimization.candidates import encode_unified_diff
from optimization.device_worker import compile_package, input_geometry, score
from optimization.jobs import device_slot, run_stage
from runner.contract import report_run_id
from runner.device import verify_assigned_device
from runner.observation import observation_task
from runner.process import save

TARGETS={"matmul_v1":{"M04":"tail"},
         "matmul_bias_silu_v1":{"M04":"fused-tail","L03":"wide"}}


def combine(anchor, variants):
    # Preserve the selected functions verbatim except for their unique dispatch names.
    base=anchor.replace("def build(", "def _body_fallback(",1).rstrip()
    names=[]
    branches=[]
    for key,src in variants.items():
        funcs={n.name:n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)}
        replace="_body_"+key
        names.append(ast.get_source_segment(src,funcs["_body_variant"]).replace("_body_variant",replace))
        branches.append(ast.unparse(funcs["build"].body[0]).replace("_body_variant",replace))
    code=base+"\n\n"+"\n\n".join(names)+"\n\ndef build(*dims, block=256, threads=128):\n"
    from textwrap import indent
    code+=indent("\n".join(branches),"    ")+"\n    return _body_fallback(*dims,block=block,threads=threads)\n"
    ast.parse(code)
    return code


def freeze(prior,bodies,out):
    items={}
    for f in sorted(prior.rglob("feedback/result.json")):
        t=open_trial(f.parents[1])
        d=read(f)
        if d["protocol"]!=t.protocol or d["g0"]!=t.g0 or t.task in items:
            raise ValueError("source provenance mismatch")
        old=d["final"]
        expected=d["graphs"].copy()
        src=t.store.load(old).files["generated.py"].decode()
        edits={}
        changes={}
        for key,case in TARGETS.get(t.task,{}).items():
            row=verify(bodies,case)[0]
            proof=receipt(bodies/case/"feedback/result.json")
            trial=read(bound(proof))
            if row["feedback_status"]!="gain" or trial["comparisons"]["anchor"]["a"]!=old:
                raise ValueError("unqualified edit")
            edits[key]=t.store.load(trial["final"]).files["generated.py"].decode()
            check_dispatch(src,edits[key],t.dims,key)
            expected[key]=trial["graphs"][key]
            changes[key]=proof
        cid=old
        if len(edits)==1:
            cid=trial["final"]
        elif edits:
            merged=combine(src,edits)
            diff=difflib.unified_diff(src.splitlines(True),merged.splitlines(True),
                                       fromfile="a/generated.py",tofile="b/generated.py")
            cid=t.store.apply(t.task,old,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id
        items[t.task]=dict(prior=receipt(f),g0=t.g0,old=old,final=cid,changes=changes,
                           expected=expected,dims=t.dims,manifest=t.store.load(cid).manifest_sha256)
    if len(items)!=10 or sum(len(e["dims"]) for e in items.values())!=100:
        raise ValueError("expected ten operators and one hundred geometries")
    tasks=sorted(items,key=lambda k:(k not in TARGETS,k))
    schedule=[tasks[i:]+tasks[:i] for i in [0,3,6,9,2,5]]
    spec=dict(tasks=items,order=schedule,code=receipt(Path(__file__)),cpu=16,relative_iqr=.1,
              minimum_exclusive=1.5,labels=list(LABELS),formal_performance_eligible=False)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"release.json",spec)


def start(t,device,work):
    args=["--task",t.task,"--candidate-id",t.g0,"--scope","all","--shape-spec",t.base["shape_spec"]]
    for key,value in t.base["plan"].items():
        args.extend(["--"+key,str(value)])
    task,_=observation_task(t.base,full=True)
    fields=("task_key","task_hash","shape_spec","inputs","plan","launch_binding","scorer_memory")
    context={k:t.base[k] for k in fields}
    context["device"]=device
    def initialize(folder,*_):
        with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
            pkg=compile_package(folder/"compile",t.parent,context,240,slot,
                                cases=input_geometry(task,context["inputs"]))
            return score(folder/"score","runner.evaluate",args,report_run_id(),[pkg],context,240,
                         slot,cpu_affinity=[16])
    work.mkdir(exist_ok=True)
    path,data=run_stage(work,"g0",args,initialize,maximum_attempts=1)
    if (data["device"]!=device or data["status"]!="provisional_pass" or data["source_candidate_id"]!=t.g0
            or any(data[k]!=t.base[k] for k in (*fields,"timing_protocol_id","tolerance_record"))):
        raise ValueError("different reference")
    t.base=data
    t.state["spec"]["baseline"]=receipt(path)
    t.state["candidates"]={t.g0:dict(evaluation=receipt(path))}


def run(out):
    spec=read(out/"release.json")
    bound(spec["code"])
    device=verify_assigned_device()
    if device["name"]!="BW1000_H":
        raise ValueError("unexpected card model")
    runroot=out/("pci-"+device["pci_bus_id"].replace(":","_"))
    runroot.mkdir(exist_ok=True)
    for i,order in enumerate(spec["order"]):
        for task in order:
            entry=spec["tasks"][task]
            folder=runroot/task
            rec=folder/f"window-{i}.json"
            if rec.exists():
                continue
            prior=bound(entry["prior"])
            t=open_trial(prior.parents[1])
            t.pci=device["pci_bus_id"]
            t.out=folder
            (folder/"admissions").mkdir(parents=True,exist_ok=True)
            final=entry["final"]
            if t.g0!=entry["g0"] or t.store.load(final).manifest_sha256!=entry["manifest"]:
                raise ValueError("source changed")
            start(t,device,folder/"reference")
            proof,data,graphs=t.measure(folder,f"test-{i}",final)
            if graphs!=entry["expected"] or data["status"]!="provisional_pass":
                raise ValueError("graph mismatch or incorrect output: "+task)
            pairs={}
            oldref=None
            if i<len(LABELS):
                for label,base in (("g0",t.g0),("old",entry["old"])):
                    if label=="old":
                        if base==final:
                            continue
                        oldref,old,oldgraphs=t.measure(folder,"previous",base)
                        if oldgraphs!=read(prior)["graphs"] or old["status"]!="provisional_pass":
                            raise ValueError("prior graph mismatch")
                    pairs[label]=checked_pair(t,folder/label,LABELS[i],base,base if i<2 else final)
            save(rec,dict(release=receipt(out/"release.json"),device=device,index=i,task=task,
                           g0=t.state["spec"]["baseline"],old=oldref,evaluation=proof,
                           pairs=pairs,graphs=graphs))
            print(i,task,sum(v>1.5 for v in timing(data).values()),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--freeze",nargs=2,type=Path)
    args=cli.parse_args()
    if args.freeze:
        freeze(*(p.resolve() for p in args.freeze),args.out.resolve())
    else:
        run(args.out.resolve())
