"""Rebuild a screened matrix body on top of the recovered delivery and check it independently."""
import argparse
import ast
import difflib
from pathlib import Path

from agent.body_acceptance import start
from agent.body_search import check
from agent.generation import read
from agent.inherited_search import open_trial, verify, pt_pass
from agent.source_scoring import receipt, bound
from agent.v2_suite import final_rows
from optimization.body_edit import route
from optimization.candidates import encode_unified_diff
from runner.device import verify_assigned_device
from runner.process import save


def merge_body(source, variant, dims):
    info = route(variant,dims)
    if info["function"]!="_body_variant" or "_confirmed_body" in source:
        raise ValueError("require one isolated new body")
    entry, = [f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef) and f.name=="build"]
    if not entry.args.vararg or entry.args.vararg.arg!="dims":
        raise ValueError("unexpected release dispatcher")
    lines = source.splitlines(True)
    lines.insert(entry.body[0].lineno-1, f"    if dims == {tuple(dims)!r}:\n        return " +
                 info["call"].replace("_body_variant","_confirmed_body")+"\n")
    lines.insert(entry.lineno-1,info["code"].replace("_body_variant","_confirmed_body")+"\n\n")
    merged = "".join(lines)
    if route(merged,dims)["function"]!="_confirmed_body":
        raise ValueError("missed target")
    return merged


def confirm(release, diagnostic, folder):
    diag=read(diagnostic)
    plan=read(bound(read(bound(diag["plan"]))["policy"]))
    task, key=plan["task"],plan["target"]
    entry=read(release)["tasks"][task]
    t=open_trial(bound(entry["prior"]).parents[1])
    device=verify_assigned_device()
    old=entry["final"]
    if (device!=plan["device"] or t.g0!=plan["g0"] or t.g0!=entry["g0"]
            or t.store.load(old).manifest_sha256!=entry["manifest"]
            or entry["expected"][key]!=read(bound(plan["release"]))["tasks"][task]["expected"][key]):
        raise ValueError("different experimental context")
    win=next(r for r in diag["history"] if r.get("candidate")==diag["screened"])
    if not win["observed"]["screened"] or win["graph"]==entry["expected"][key]:
        raise ValueError("no screened gain")
    src=t.store.load(old).files["generated.py"].decode()
    candidate=t.store.load(win["candidate"]).files["generated.py"].decode()
    code=merge_body(src,candidate,t.dims[key])
    diff=difflib.unified_diff(src.splitlines(True),code.splitlines(True),
                              fromfile="a/generated.py",tofile="b/generated.py")
    cid=t.store.apply(task,old,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id
    t.out,t.pci,t.target=folder,device["pci_bus_id"],key
    (folder/"admissions").mkdir(parents=True,exist_ok=True)
    spec=dict(release=receipt(release),diagnostic=receipt(diagnostic),old=old,candidate=cid,
              code=receipt(Path(__file__)),device=device,task=task,target=key,formal_performance_eligible=False)
    if (folder/"plan.json").exists():
        if read(folder/"plan.json")!=spec:
            raise ValueError("changed confirmation")
    else:
        save(folder/"plan.json",spec)
    start(t,device,folder/"reference")
    proof,_=verify(t,folder,old,entry["expected"],"parent")
    expected=entry["expected"] | {key:win["graph"]}
    checks=[verify(t,folder,cid,expected,f"torch-{i}") for i in range(3)]
    row=final_rows([r for _,r in checks],list(t.dims),None)[key]
    print("torch",row["pytorch"],row["pytorch_relative_iqr"],flush=True)
    pair=check(t,folder/"challenge",old,cid)
    decision=pair["decision"]["shapes"][key]
    final=cid if decision["status"]=="gain" else old
    save(folder/"result.json",dict(plan=receipt(folder/"plan.json"),parent=proof,
         checks=[p for p,_ in checks],candidate_graphs=expected,pair=pair,final=final,
         candidate_torch=row["pytorch"],pt_pass=pt_pass(row),formal_performance_eligible=False))
    print("confirmed",decision,final,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("release","diagnostic","out"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    confirm(args.release.resolve(),args.diagnostic.resolve(),args.out.resolve())
