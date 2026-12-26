"""Matched, full-operator BW1000 matrix comparisons over the actual merged release."""
import argparse
import difflib
from pathlib import Path

from agent.body_acceptance import start
from agent.generation import read
from agent.inherited_search import checked_pair, open_trial, timing, verify
from agent.source_scoring import receipt, bound
from optimization.candidates import encode_unified_diff
from optimization.matrix_branch import specialize, resolve, launch
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save

PLAIN = "matmul_v1"
FUSED = "matmul_bias_silu_v1"
SWEEP = {PLAIN:[{"L01":[64,64,64,128], "M04":[32,64,16,128]},
                {"L01":[32,64,64,128], "M04":[64,32,32,128]},
                {"L01":[64,32,64,128], "M04":[64,64,32,128]}],
         FUSED:[{"L04":[128,64,16,256]}, {"L04":[64,128,16,256]}]}


def source(t,cid):
    return t.store.load(cid).files["generated.py"].decode()


def build(t,old,edits):
    src=source(t,old)
    merged=specialize(src,{tuple(t.dims[k]):edit for k,edit in edits.items()})
    diff=difflib.unified_diff(src.splitlines(True),merged.splitlines(True),
                              fromfile="a/generated.py",tofile="b/generated.py")
    return t.store.apply(t.task,old,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id


def frozen(release,task):
    entry=read(release)["tasks"][task]
    t=open_trial(bound(entry["prior"]).parents[1])
    if (t.task!=task or t.dims!=entry["dims"] or t.g0!=entry["g0"]
            or t.store.load(entry["final"]).manifest_sha256!=entry["manifest"]):
        raise ValueError("source or geometry changed")
    return t,entry


def bind(t,entry,device,folder):
    if device["name"]!="BW1000_H":
        raise ValueError("unexpected card")
    t.pci=device["pci_bus_id"]
    t.out=folder
    (folder/"admissions").mkdir(parents=True,exist_ok=True)
    start(t,device,folder/"reference")
    return verify(t,folder,entry["final"],entry["expected"],"release")


def freeze(path,spec):
    if not path.exists():
        save(path,spec)
    elif read(path)!=spec:
        raise ValueError("protocol drift")


def screen(t,work,cid,base,graphs,keys):
    work.mkdir(parents=True,exist_ok=True)
    proof,data,actual=t.measure(work,"test",cid)
    if data["status"]!="provisional_pass":
        return dict(evaluation=proof,error="incorrect")
    if any(actual[k]!=graphs[k] for k in t.dims if k not in keys):
        raise ValueError("non-target graph changed")
    changed=[k for k in keys if actual[k]!=graphs[k]]
    if not changed:
        return dict(evaluation=proof,error="equivalent")
    direct=checked_pair(t,work,"challenge",base,cid)
    rows={}
    for k in changed:
        pair=direct["summary"]["shapes"][k]
        rows[k]=dict(torch=timing(data)[k],vs_base=pair["speedup"],
                     iqr=max(pair[s]["relative_iqr"] for s in ("candidate","reference")))
    return dict(evaluation=proof,graphs=actual,direct=direct,rows=rows)


def run(release,out,prepare):
    for task,series in SWEEP.items():
        t,entry=frozen(release,task)
        old=entry["final"]
        candidates=[build(t,old,{k:(v,None) for k,v in cfg.items()}) for cfg in series]
        print(task,[c[:8] for c in candidates],flush=True)
        if prepare:
            continue
        device=verify_assigned_device()
        folder=out/task
        folder.mkdir(parents=True,exist_ok=True)
        spec=dict(old=old,release=receipt(release),task=task,device=device,configs=series,
                  candidates=candidates,code=[receipt(Path(__file__)),receipt(ROOT/"optimization/matrix_branch.py")],
                  formal_performance_eligible=False)
        freeze(folder/"plan.json",spec)
        proof,parent=bind(t,entry,device,folder)
        print("reference",{k:timing(parent)[k] for k in series[0]},flush=True)
        history=[]
        for i,(cid,cfg) in enumerate(zip(candidates,series)):
            work=folder/f"trial-{i}"
            row=screen(t,work,cid,old,entry["expected"],cfg)
            row.update(candidate=cid,config=cfg)
            history.append(row)
            freeze(work/"result.json",row)
            print(i,row.get("rows",row.get("error")),flush=True)
        freeze(folder/"result.json",dict(plan=receipt(folder/"plan.json"),parent=proof,history=history))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--prepare",action="store_true")
    args=cli.parse_args()
    run(args.release.resolve(),args.out.resolve(),args.prepare)
