"""Freeze independently confirmed source edits for the six-window engineering regression."""
import argparse
import ast
import difflib
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import freeze, frozen, source
from agent.source_scoring import receipt, bound
from analysis.body_results import compare
from analysis.exploration_gate import audit
from optimization.candidates import encode_unified_diff
from optimization.exploration_policy import DEVELOPMENT, TARGETS


def combine(original,branches):
    """Preserve each winning dispatch and its single new function byte-for-byte."""
    old={n.name for n in ast.parse(original).body if isinstance(n,ast.FunctionDef)}
    base,=[n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=="build"]
    names=set()
    helpers,guards=[],[]
    for dims,src in branches:
        functions={n.name:n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)}
        name,=set(functions)-old
        guard=functions["build"].body[0]
        if (not isinstance(guard,ast.If) or ast.unparse(guard.test.left)!="dims"
                or ast.literal_eval(guard.test.comparators[0])!=tuple(dims) or name in names
                or name not in {node.id for node in ast.walk(guard) if isinstance(node,ast.Name)}):
            raise ValueError("not a single independent shape-local edit")
        names.add(name)
        lines=src.splitlines(True)
        fn=functions[name]
        helpers.append("".join(lines[fn.lineno-1:fn.end_lineno])+"\n")
        guards.append("".join(lines[guard.lineno-1:guard.end_lineno]))
    lines=original.splitlines(True)
    lines.insert(base.body[0].lineno-1,"".join(guards))
    lines.insert(base.lineno-1,"".join(helpers))
    merged="".join(lines)
    ast.parse(merged)
    return merged


def select(release,batches,key,entry):
    """Earlier confirmed edits keep precedence. Never rank independent trials by latency."""
    _,shape=TARGETS[key]
    accepted=[]
    for runs in batches:
        for arm in ("feedback","blind"):
            folder=runs/key/arm
            plan,history=audit(folder,key,arm)
            if bound(plan["release"])!=release:
                raise ValueError("different release")
            result=read(folder/"result.json")
            cid=result["final"]
            if cid==entry["final"]:
                continue
            if cid!=result["screened"] or compare(result["comparison"],entry["final"],cid,
                   shape,plan["device"]["pci_bus_id"])["status"]!="gain":
                raise ValueError("unconfirmed selection")
            hit,=[h for h in history if h.get("candidate")==cid and h["phase"]=="timed"]
            accepted.append((cid,hit["graph"],arm+"-"+hit["origin"],receipt(folder/"result.json")))
    return accepted


def assemble(release,runs,out,targets,additional=()):
    spec=read(release)
    chosen={}
    batches=[runs,*additional]
    if len(set(batches))!=len(batches) or len(set(targets))!=len(targets):
        raise ValueError("duplicate batch or target")
    alternatives={}
    for key in targets:
        task,shape=TARGETS[key]
        entry=spec["tasks"][task]
        accepted=select(release,batches,key,entry)
        if accepted:
            chosen.setdefault(task,{})[shape]=accepted[0]
            alternatives[key]=[v[3] for v in accepted[1:]]
    for task,edits in chosen.items():
        t,entry=frozen(release,task)
        old=entry["final"]
        if len(edits)==1:
            cid=next(iter(edits.values()))[0]
        else:
            original=source(t,old)
            merged=combine(original,[(t.dims[key],source(t,v[0])) for key,v in edits.items()])
            diff=difflib.unified_diff(original.splitlines(True),merged.splitlines(True),
                fromfile="a/generated.py",tofile="b/generated.py")
            cid=t.store.apply(t.task,old,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id
        for key,(_,graph,origin,proof) in edits.items():
            entry["expected"][key]=graph
            entry.setdefault("matrix_origins",{})[key]=origin
            entry["changes"][key]=proof
        entry.update(final=cid,manifest=t.store.load(cid).manifest_sha256)
        spec["tasks"][task]=entry
    spec["exploration"]=dict(release=receipt(release),targets=list(targets),
                             code=receipt(Path(__file__)),order=["feedback","blind"],
                             batches=list(map(str,batches)),not_selected=alternatives)
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"release.json",spec)
    print({k:list(v) for k,v in chosen.items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("release","runs","out"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--targets",nargs="+",choices=DEVELOPMENT,default=DEVELOPMENT)
    cli.add_argument("--additional",action="append",type=Path,default=[])
    args=cli.parse_args()
    assemble(args.release.resolve(),args.runs.resolve(),args.out.resolve(),args.targets,
             [p.resolve() for p in args.additional])
