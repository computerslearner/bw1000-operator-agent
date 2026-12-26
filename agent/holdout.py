"""Freeze and score one unseen 1/2/2 panel per operator. No search on panel outcomes."""
import argparse
import ast
import difflib
import importlib
import json
from pathlib import Path

from agent.backend import comparison_summary
from agent.generation import read
from agent.matrix_sweep import freeze, frozen, source
from agent.source_scoring import receipt, bound
from agent.v2_suite import admitted
from optimization.candidates import encode_unified_diff
from optimization.device_worker import compile_package, container, run_container
from optimization.holdout import inputs
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device import verify_assigned_device

# Chosen without performance results. Each anchor is used once per task.
PANEL = {
  1: {"S01":[384],"M02":[24576],"M04":[393219],"L01":[1572864],"L03":[12582912]},
  2: {"S02":[24,256],"M01":[192,1024],"M04":[321,1003],"L02":[1536,4096],"L04":[1792,8192]},
  3: {"S02":[128,128,128],"M02":[1792,128,512],"M04":[321,897,513],
      "L03":[640,3584,4096],"L04":[3584,640,4096]}}


def remap_groups(tree,mapping):
    """Recompute frozen group strides. Use natural order when a group would be partial."""
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for branch in functions["build"].body:
        if not (isinstance(branch,ast.If) and isinstance(branch.test,ast.Compare)
                and ast.unparse(branch.test.left)=="dims"):
            continue
        old=ast.literal_eval(branch.test.comparators[0])
        if old not in mapping or len(old)!=3:
            continue
        call=branch.body[0].value
        if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name):
            continue
        fn=functions.get(call.func.id)
        if fn is None or "_linear" not in ast.unparse(fn):
            continue
        kernel,=[n for n in ast.walk(fn) if isinstance(n,ast.With)]
        bm,bn=map(ast.literal_eval,call.args[-4:-2])
        nx=(old[1]+bn-1)//bn
        group=ast.literal_eval(kernel.body[1].value.left.right)
        expected=ast.parse(f"_linear = _gy * {nx} + _gx\nbx = _linear // {group} % {nx}\n"
                           f"by = _linear // {nx*group} * {group} + _linear % {group}")
        if ast.dump(ast.Module(body=kernel.body[:3],type_ignores=[]))!=ast.dump(expected):
            raise ValueError("unrecognized grouped kernel")
        m,n,_=mapping[old]
        cols,rows=(n+bn-1)//bn,(m+bm-1)//bm
        if rows%group:
            kernel.body[:3]=ast.parse("bx = _gx\nby = _gy").body
        else:
            kernel.body[:3]=ast.parse(f"_linear = _gy * {cols} + _gx\nbx = _linear // {group} % {cols}\n"
                           f"by = _linear // {cols*group} * {group} + _linear % {group}").body


def project(src,mapping):
    """Copy only literal dispatch routes. Never rewrite algorithm constants or tensor contents."""
    tree=ast.parse(src)
    remap_groups(tree,mapping)
    changed=0
    def route(node):
        nonlocal changed
        if isinstance(node,ast.Tuple) and all(isinstance(a,ast.Constant) for a in node.elts):
            dims=ast.literal_eval(node)
            if dims in mapping:
                changed+=1
                return ast.parse(repr(mapping[dims]),mode="eval").body
        return node
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or "build" not in fn.name and "fallback" not in fn.name:
            continue
        for n in ast.walk(fn):
            if isinstance(n,ast.Compare) and ast.unparse(n.left) in ("dims","(m, n, k)","(M, N)","(N,)"):
                n.comparators=[route(x) for x in n.comparators]
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="get" and isinstance(n.func.value,ast.Dict):
                d=n.func.value
                d.keys=[route(x) for x in d.keys]
    return (ast.unparse(tree)+"\n" if changed else src),changed


def cases_for(task,dims):
    module=importlib.import_module("tasks."+task+".reference")
    rows={}
    for shape in PANEL[len(module.TASK.dimensions)].values():
        k="x".join(map(str,shape))
        if shape in dims.values():
            raise ValueError("overlapping geometry")
        xs=inputs(module,shape,"zeros",37201)
        io=[[list(x.shape),str(x.dtype).split(".")[-1]] for x in xs]
        io.append([list(module.TASK.output_shape(xs)),module.TASK.output_dtype])
        rows[k]=dict(key=k,shape=shape,io=io)
    return rows


def prepare(release,out):
    import torch
    torch.set_num_threads(1)
    tasks={}
    for task in read(release)["tasks"]:
        t,e=frozen(release,task)
        panel=PANEL[len(t.dims["M01"])]
        src=source(t,e["final"])
        text,count=project(src,{tuple(t.dims[k]):tuple(v) for k,v in panel.items()})
        cid=e["final"]
        if src!=text:
            diff=difflib.unified_diff(src.splitlines(True),text.splitlines(True),fromfile="a/generated.py",tofile="b/generated.py")
            cid=t.store.apply(task,cid,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id
        tasks[task]=dict(anchor=e["final"],candidate=cid,manifest=t.store.load(cid).manifest_sha256,
                         dispatch_changes=count,cases=cases_for(task,t.dims),routes=panel,
                         reference=receipt(ROOT/"tasks"/task/"reference.py"))
    if len(tasks)!=10:
        raise ValueError("requires ten tasks")
    out.mkdir(exist_ok=True,parents=True)
    freeze(out/"plan.json",dict(release=receipt(release),tasks=tasks,windows=3,
       source=[receipt(Path(__file__)),receipt(ROOT/"optimization/holdout.py")],
       workload="synthetic development transfer; call frequency unknown",formal_performance_eligible=False))
    print("frozen",len(tasks),sum(len(v["cases"]) for v in tasks.values()))


def run(out):
    plan=read(out/"plan.json")
    release=bound(plan["release"])
    for p in plan["source"]:
        bound(p)
    device=verify_assigned_device()
    freeze(out/"device.json",device)
    for task,item in plan["tasks"].items():
        bound(item["reference"])
        t,e=frozen(release,task)
        t.out=out/task
        t.pci=device["pci_bus_id"]
        (t.out/"admissions").mkdir(exist_ok=True,parents=True)
        candidate=t.store.load(item["candidate"])
        if candidate.manifest_sha256!=item["manifest"] or e["final"]!=item["anchor"]:
            raise ValueError("source identity changed")
        ctx=t.base | {"device":device}
        with admitted(t.out,t.pci),device_slot(wait_seconds=120) as slot:
            pkg=compile_package(t.out/"compile",candidate,ctx,300,slot,cases=item["cases"])
        proofs=[]
        for i in range(plan["windows"]):
            work=t.out/f"window-{i}"
            dest=work/"output"
            dest.mkdir(exist_ok=True,parents=True)
            req=work/"request.json"
            freeze(req,dict(task=task,cases={k:v["shape"] for k,v in item["cases"].items()},seed=37201+i))
            if not (dest/"result.json").exists():
                with admitted(t.out,t.pci),device_slot(wait_seconds=120) as slot:
                    cmd,bind=container(work,memory="16g")
                    bind(pkg,"/panel.json")
                    bind(ROOT/"tasks"/task,ROOT/"tasks"/task)
                    bind(req,"/request.json")
                    bind(dest,"/out",readonly=False)
                    run_container(work,cmd+["--cpuset-cpus","16"],["-m","optimization.holdout"],300,slot)
            data=read(dest/"result.json")
            if (data["device"]!=device or data["request"]!=receipt(req)["sha256"] or
                data["package"]!=receipt(pkg)["sha256"] or data["launch"]!=t.base["launch_binding"]
                    or set(data["rows"])!=set(item["cases"])):
                raise ValueError("wrong panel binding")
            proofs.append(receipt(dest/"result.json"))
        rows={}
        for k in item["cases"]:
            values=[read(bound(p))["rows"][k] for p in proofs]
            ratios=[]
            iqrs=[]
            for row in values:
                if row["checks"]==["provisional_pass"]*3:
                    sample=row["timing"]
                    summary=comparison_summary(dict(status="diagnostic_measured",full_shape_ids=[k],
                         timing=dict(shapes=[dict(sample,shape_id=k)])))
                    iqrs.append(summary["max_relative_iqr"])
                    ratios.append(sample["wall_speedup"])
            rows[k]=dict(correct=len(ratios)==3,torch=ratios,iqr=iqrs,
                         passed=len(ratios)==3 and min(ratios)>1.5 and max(iqrs)<=.10)
        freeze(t.out/"result.json",dict(plan=receipt(out/"plan.json"),device=device,windows=proofs,rows=rows))
        print(task,sum(v["passed"] for v in rows.values()),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--freeze",type=Path)
    args=cli.parse_args()
    if args.freeze:
        prepare(args.freeze.resolve(),args.out.resolve())
    else:
        run(args.out.resolve())
