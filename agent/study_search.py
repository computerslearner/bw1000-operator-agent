"""Four equal-budget search arms and matched continuations of one recorded draft."""
import argparse
import ast
import difflib
import time
from pathlib import Path

from agent.body_search import check
from agent.exploration import context,graph,measure,profiles
from agent.generation import read
from agent.inherited_search import timing
from agent.matrix_sweep import freeze,source
from agent.scoped_proposal import ask
from agent.source_scoring import bound,receipt
from agent.study_starts import schedule
from analysis.body_audit import dispatch
from analysis.body_results import compare
from optimization.candidates import encode_unified_diff
from optimization.exploration_policy import actions,check_launch,initial,plan_edit,render,view
from optimization.matrix_branch import resolve
from optimization.matrix_exploration import next_parent,repair_hint
from runner.device import verify_assigned_device


def frame(key,raw,registered,dims):
    """The registered editable target is shared. Other shapes keep this run's G0."""
    if raw.count("def build(")!=1 or "_study_g0" in raw:
        raise ValueError("cannot preserve G0 fallback")
    text=raw.replace("def build(","def _study_g0(",1).rstrip()+"\n\n"
    dims=tuple(dims)
    root=initial(key,registered,dims)
    if key=="layer":
        fn,=[n for n in ast.parse(registered).body if getattr(n,"name","")=="_resident"]
        text+="import tilelang\nimport tilelang.language as T\n"+ast.get_source_segment(registered,fn)
        text+=f"""
def build(*dims, block=256, threads=128):
    cfg = {{{dims!r}: (256, {root.cfg[0]})}}.get(dims)
    if cfg is None:
        return _study_g0(*dims, block=block, threads=threads)
    return tilelang.compile(_resident(*dims, cfg[1]), target={{"kind":"hcu","mcpu":"gfx936"}})
"""
    else:
        info=resolve(registered,dims)
        text+=info["code"]+f"""
def build(*dims, block=256, threads=128):
    if dims == {dims!r}:
        return {info['function']}(*dims, {', '.join(map(str,root.cfg))})
    return _study_g0(*dims, block=block, threads=threads)
"""
    if initial(key,text,dims).identity!=root.identity:
        raise ValueError("template changed during transfer")
    return text


def apply(t,base,src,text):
    diff=difflib.unified_diff(src.splitlines(True),text.splitlines(True),
                              fromfile="a/generated.py",tofile="b/generated.py")
    return t.store.apply(t.task,base,encode_unified_diff(diff),shape_spec=t.base["shape_spec"]).id


def execute(t,key,arm,out,base,src,root,expected,fixed,first=None):
    mode=arm if arm in ("feedback","blind") else "greedy"
    programs={base:root}
    graphs={base:expected}
    history=[]
    seen={root.identity}
    dims=t.dims[t.target]
    out.mkdir(exist_ok=True)
    for i in range(1,4):
        parent,leader=next_parent(base,history,mode)
        p=programs[parent]
        work=out/f"turn-{i}"
        work.mkdir(exist_ok=True)
        rec=work/"turn.json"
        if rec.exists() or i==1 and first:
            row=read(rec) if rec.exists() else read(bound(first))
            if (row["parent"],row["opponent"])!=(parent,leader):
                raise ValueError("checkpoint lineage mismatch")
            if i==1 and first:
                row=dict(row,shared=first,model_calls=0,challenges=0,compilations=0)
                freeze(rec,row)
            elif row["model_calls"]:
                dispatch(work)
                for field in ("request","response"):
                    if bound(row[field])!=work/(field+".json"):
                        raise ValueError("wrong proposal evidence")
            if row["phase"]=="timed":
                child,meta=plan_edit(key,dims,p,row["edit"],seen)
                if meta["signature"]!=row["signature"]:
                    raise ValueError("checkpoint program changed")
                cid=row["candidate"]
                programs[cid]=child
                graphs[cid]=expected|{t.target:row["graph"]}
                t.state["candidates"][cid]=dict(evaluation=row["evaluation"])
                graph(t,cid,row["graph"])
                bound(row["direct"])
            if "signature" in row:
                seen.add(row["signature"])
            history.append(row)
            continue
        repair=history[-1].get("repair") if parent!=leader and mode=="feedback" else None
        payload=view(key,dims,p,history,mode,seen,repair)
        payload["hardware"]=dict(arch="gfx936",wave=64,cu=80,lds_limit=65536,
            actual=check_launch(key,dims,p,graph(t,parent,graphs[parent][t.target])))
        if mode!="blind" and not history:
            payload["starting_vs_torch"]=timing(read(bound(t.state["candidates"][base]["evaluation"])))[t.target]
        row=dict(phase="parse",parent=parent,opponent=leader,model_calls=int(arm!="fixed"),
                 compilations=0,challenges=0)
        if arm in ("fixed","menu"):
            available=actions(key,dims,p,seen)
            payload["available"]={k:available[k] for k in fixed if k in available}
            if not payload["available"]:
                row.update(phase="exhausted",model_calls=0)
                freeze(rec,row)
                history.append(row)
                continue
        try:
            if arm=="fixed":
                proposal=dict(launch=next(iter(payload["available"])),body="",hypothesis="fixed order")
            elif arm=="menu":
                from agent.study_menu import choose
                proposal=choose(work,payload)
            else:
                proposal=ask(work,key,payload,p)
            row.update(proposal=proposal)
            focus=payload["scope"]=="interior"
            edit=proposal|{"launch":"MAIN"} if focus else proposal
            row["edit"]=edit
            child,meta=plan_edit(key,dims,p,edit,seen,main_only=focus)
            if i==1 and arm in ("feedback","blind") and not meta["structural"]:
                raise ValueError("first proposal must change data flow or work partition")
            text=render(key,src,dims,child)
        except (ValueError,TypeError,KeyError,SyntaxError) as err:
            if row["model_calls"] and not (work/"response.json").exists():
                raise
            row.update(error=str(err)[:250],phase="duplicate" if str(err).startswith(("equivalent","repeated")) else "parse")
        else:
            cid=apply(t,base,src,text)
            seen.add(child.identity)
            row.update(meta,candidate=cid)
            measure(t,key,work,row,child,graphs)
            if row["phase"]=="timed":
                programs[cid]=child
                ratio=None
                if arm in ("menu","feedback") and i<3 and not any("profiles" in h for h in history):
                    pair,ratio=profiles(t,work,[leader,cid],graphs)
                    row.update(profiles=pair,observation=dict(kernel_speedup=ratio))
                if mode=="feedback" and i<3 and key!="layer" and row["structural"]:
                    row["repair"]=repair_hint(child.body,row["launch"],row["stats"],ratio)
        if row["model_calls"]:
            dispatch(work)
            row.update(request=receipt(work/"request.json"),response=receipt(work/"response.json"))
        freeze(rec,row)
        history.append(row)
    return history,next_parent(base,history,mode)[1]


def study(path,item,spec,device):
    key=item["key"]
    result=read(path/"result.json")
    if result["status"]!="ready":
        return
    out=path/"search"
    if (out/"result.json").exists():
        return
    (out/"admissions").mkdir(parents=True,exist_ok=True)
    baseline=read(bound(result["baseline"]))
    t,_,registered,root=context(bound(spec["release"]),key)
    t.g0=baseline["candidate"]
    t.parent=t.store.load(t.g0)
    t.pci=device["pci_bus_id"]
    t.out=out
    t.base=read(bound(baseline["timed"]))
    if t.base["device"]!=device or t.base["source_candidate_id"]!=t.g0 or t.base["status"]!="provisional_pass":
        raise ValueError("invalid study G0")
    t.state["spec"]["baseline"]=baseline["timed"]
    t.state["candidates"]={t.g0:dict(evaluation=baseline["timed"])}
    raw=source(t,t.g0)
    src=frame(key,raw,registered,t.dims[t.target])
    base=apply(t,t.g0,raw,src)
    _,_,original=t.measure(out,"fresh-g0",t.g0)
    proof,report,expected=t.measure(out,"common",base)
    if (report["status"]!="provisional_pass" or
            any(original[q]!=expected[q] for q in t.dims if q!=t.target)):
        raise ValueError("invalid shared basis")
    freeze(out/"basis.json",dict(g0=t.g0,candidate=base,report=proof,graphs=expected,
           g0_report=t.state["candidates"][t.g0]["evaluation"]))
    ids={"base":base,"g0":t.g0}
    graphs={base:expected[t.target],t.g0:original[t.target]}
    traces={}
    arms=[(a,a,None) for a in item["arms"]]
    if item["shared"]:
        order=["feedback","blind"] if item["index"]%2 else ["blind","feedback"]
        arms.extend(("shared-"+a,a,out/"blind/turn-1/turn.json") for a in order)
    for name,arm,first in arms:
        t.state["started"]=time.time()
        history,winner=execute(t,key,arm,out/name,base,src,root,expected,spec["fixed"],
                               receipt(first) if first else None)
        traces[name]=[receipt(out/name/f"turn-{i}/turn.json") for i in range(1,4)]
        for h in history:
            if h["phase"]=="timed":
                graphs[h["candidate"]]=h["graph"]
        ids[name]=winner
        if arm=="feedback":
            ids[name.replace("feedback","first")]=next_parent(base,history[:1],arm)[1]
        print(path.name,name,winner[:10],flush=True)
    pairs={}
    seen={}
    t.state["started"]=time.time()
    def paired(a,b):
        left,right=ids[a],ids[b]
        label=a+"-vs-"+b
        if graphs[left]==graphs[right]:
            pairs[label]=dict(status="same_graph")
            return
        if (left,right) not in seen:
            seen[left,right]=check(t,out/label,left,right)
        validation=seen[left,right]
        status=compare(validation,left,right,t.target,t.pci)["status"]
        pairs[label]=dict(status=status,comparison=validation)
    paired("g0","base")
    for other in ("base","fixed","menu","first","blind"):
        paired(other,"feedback")
    if item["shared"]:
        for other in ("shared-first","shared-blind"):
            paired(other,"shared-feedback")
    freeze(out/"result.json",dict(ids=ids,traces=traces,pairs=pairs,graphs=graphs,
           basis=receipt(out/"basis.json"),formal_performance_eligible=False))


def run(out):
    spec=read(out/"plan.json")
    for ref in spec["code"]+[spec["release"],spec["model"]]:
        bound(ref)
    device=verify_assigned_device()
    if read(out/"device.json")!=device or len(spec["starts"])!=15:
        raise ValueError("wrong device or start count")
    for item,expected in zip(spec["starts"],schedule()):
        if any(item[k]!=v for k,v in expected.items()):
            raise ValueError("schedule drift")
        study(out/(item["key"]+"-"+str(item["index"])),item,spec,device)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.out.resolve())
