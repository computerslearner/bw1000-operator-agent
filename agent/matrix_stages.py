"""Two-stage engineering probes with the same isolated scorer as the source agent."""
import argparse
import difflib
from pathlib import Path
from agent.body_search import check, profile
from agent.exploration import context, graph
from agent.inherited_search import checked_pair, timing
from agent.matrix_sweep import bind, freeze
from agent.source_scoring import receipt
from optimization.candidates import encode_unified_diff
from optimization.matrix_stages import staged, verify_graph
from runner.contract import ROOT
from runner.device import verify_assigned_device


def build(release,key):
    t,entry,src,_ = context(release,key)
    mode = {"aligned":"split","tall":"epilogue"}[key]
    dims = t.dims[t.target]
    text,cfg = staged(src,dims,mode)
    diff = difflib.unified_diff(src.splitlines(True),text.splitlines(True),
                               fromfile="a/generated.py",tofile="b/generated.py")
    cid = t.store.apply(t.task,entry["final"],encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id
    return t,entry,cid,cfg,mode


def run(release,key,out):
    t,entry,cid,cfg,mode = build(release,key)
    base = entry["final"]
    key = t.target
    device = verify_assigned_device()
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"plan.json",dict(device=device,release=receipt(release),source=receipt(Path(__file__)),
           generator=receipt(ROOT/"optimization/matrix_stages.py"),model_calls=0,mode=mode,cfg=cfg,
           base=base,candidate=cid,target=key,formal_performance_eligible=False))
    _,before = bind(t,entry,device,out)
    proof,data,actual = t.measure(out,"trial",cid)
    if data["status"]!="provisional_pass" or any(
            actual[k]!=entry["expected"][k] for k in t.dims if k!=key):
        raise ValueError("incorrect output or scope mismatch")
    topology = verify_graph(mode,t.dims[key],cfg,graph(t,cid,actual[key]))
    challenge = checked_pair(t,out,"challenge",base,cid)
    pair = challenge["summary"]["shapes"][key]
    summary = dict(plan=receipt(out/"plan.json"),evaluation=proof,topology=topology,
                   torch=timing(data)[key],baseline=timing(before)[key],direct=challenge,
                   graphs=actual,formal_performance_eligible=False)
    freeze(out/"screened.json",summary)
    print(mode,summary["baseline"],summary["torch"],pair["speedup"],flush=True)
    for role,candidate in (("current",base),("two_launch",cid)):
        work = out/role
        work.mkdir(exist_ok=True)
        path,obs = profile(t,work,candidate)
        summary[role] = dict(report=path,observation=obs)
    if pair["speedup"]>=1.03:
        summary["comparison"] = check(t,out/"independent",base,cid)
    freeze(out/"result.json",summary)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--key",choices=("aligned","tall"),required=True)
    args = cli.parse_args()
    run(args.release.resolve(),args.key,args.out.resolve())
