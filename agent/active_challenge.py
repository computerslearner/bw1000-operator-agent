"""Development follow-up: spend idle model turns exploring real alternatives, keep safe fallback."""
import argparse
import math
from pathlib import Path

from agent.advisor import Advisor
from agent.generation import read
from agent.inherited_search import (advance, checked_pair, confirm, controls, open_trial, pt_pass,
                                    reject, timing, verify)
from agent.schedule_search import geometry
from agent.source_scoring import bound, receipt, noise_gate
from agent.v2_suite import CONFIG, final_rows, service
from optimization.device_worker import CACHE
from optimization.inherited_program import build
from optimization.inherited_rows import options
from runner.process import save

NORM = ("layernorm_compat_v1","rmsnorm_v1","residual_rmsnorm_v1")
SYSTEM = """为BW1000设计一轮实测。对每个列出的形状选择一项新实验。验证新方案，只有实测稳定获益才会晋升。
完整调用已超过PyTorch 1.5倍也要继续优化当前赢家。rowT为每行T线程，groupRxT为每块R行每行T线程。
小列宽测试多行并发以减少跨wave开销，宽行控制每线程工作量与寄存器，网格须兼顾80CU。
反馈为[相对PyTorch,相对上轮赢家,实发块数,状态]，比值越大越好。只输出每个形状的选择和一句中文预测。"""


def alternatives(t, parent, tried):
    result={}
    for k,dims in t.dims.items():
        names=[v for v in options(t.task,dims) if v not in tried[k] and v!=parent[k]]
        if names:
            result[k]=names
    return result


def propose(folder,t,parent,history,menu):
    fields={k:dict(enum=v) for k,v in menu.items()}
    fields["focus_shape"]=dict(enum=list(menu))
    schema=dict(type="object",properties=fields,required=list(fields),additionalProperties=False)
    data=dict(task=t.task, shapes=t.dims, hardware=t.facts["hardware"], current=parent, available=menu,
              history=[dict(action=r["edits"],feedback=r["observed"]) for r in history])
    advisor=Advisor(dict(read(CONFIG)["model"],max_tokens=1600,thinking_token_budget=512),
                    system=SYSTEM.replace("一句中文预测","重点形状编号focus_shape"),response_schema=schema)
    if not (folder/"request.json").exists():
        with service(CONFIG,str(folder)):
            try:
                proposal,usage=advisor.propose(data,folder,600)
            except ValueError:
                if not invalid(folder):
                    raise
                return {}
    elif invalid(folder):
        return {}
    else:
        raise ValueError("refuse to overwrite an existing request")
    save(folder/"decision.json",dict(proposal=proposal,usage=usage))
    if set(proposal)!=set(fields) or any(proposal[k] not in v for k,v in menu.items()):
        raise ValueError("invalid active trial")
    return {k:proposal[k] for k in menu}


def invalid(folder):
    state=read(folder/"request-state.json")
    return (state["status"]=="invalid_response"
            and state["request_sha256"]==receipt(folder/"request.json")["sha256"]
            and state["response_sha256"]==receipt(folder/"response.json")["sha256"])


def protocol(t):
    return dict(previous=receipt(t.out/"feedback/result.json"),protocol=t.protocol,
                policy=receipt(Path(__file__)),budget=3,formal_performance_eligible=False)


def run(t,out):
    frozen=read(out/"plan.json")
    if frozen!=protocol(t):
        archive=out.parents[1]/"active-original.py"
        if (frozen!={**protocol(t),"policy":frozen["policy"]} or not invalid(out/"turn-1")
                or receipt(archive)["sha256"]!=frozen["policy"]["sha256"]):
            raise ValueError("changed active trial")
        save(out/"continuation.json",dict(previous=receipt(archive),resume=protocol(t),
                                          first_attempt=receipt(out/"turn-1/request-state.json")))
    prev=read(bound(protocol(t)["previous"]))
    if prev["final"]!=t.seed or prev["graphs"]!=t.seed_graphs:
        raise ValueError("expected unchanged first campaign")
    aa=controls(t,out/"controls",t.seed)
    gates=[noise_gate(r["summary"],dict(max_relative_iqr=.1,min_gain_floor=.03)) for r in aa]
    if not all(g["stable"] for g in gates):
        raise ValueError("unstable self-control")
    threshold=max(g["min_gain"] for g in gates)
    current,parent,graphs=t.seed,t.start,t.seed_graphs
    tried={k:{parent[k]} for k in parent}
    visited={k:{graphs[k],t.graphs[k]} for k in parent}
    history=[]
    for idx in range(3):
        work=out/f"turn-{idx+1}"
        work.mkdir(exist_ok=True)
        menu=alternatives(t,parent,tried)
        if not menu:
            break
        edits=propose(work,t,parent,history,menu)
        if not edits:
            record=dict(parent=current,edits={},observed=dict(status="invalid_response"),
                        incumbent=current,selected=parent,failed=receipt(work/"request-state.json"))
            history.append(record)
            save(work/"turn.json",record)
            continue
        for k,v in edits.items():
            tried[k].add(v)
        child={**parent,**edits}
        cid=build(t,child)
        ref,data,actual=t.measure(work,"test",cid)
        record=dict(parent=current,edits=edits,candidate=cid,measurement=ref,
                    model=receipt(work/"decision.json"))
        if data["status"]=="provisional_pass":
            pair=checked_pair(t,work,"challenge",current,cid)
            record["pair"]=pair
            pkg,=[p for p in CACHE.glob("*/"+cid+".json") if receipt(p)["sha256"]==data["device_packages"][cid]]
            cases=read(pkg)["cases"]
            blocks={k:math.prod(cases[geometry(v)]["graph"]["calls"][0]["grid"]) for k,v in t.dims.items()}
            new,expected,record["observed"]=advance(parent,child,graphs,actual,visited,timing(data),
                                                     pair["summary"]["shapes"],threshold,blocks)
            if new!=parent:
                current=build(t,new)
                if current!=cid:
                    record["merge"],_=verify(t,work,current,expected,"merge")
                parent,graphs=new,expected
        else:
            record["observed"]={"status":data["status"]}
        record.update(incumbent=current,selected=parent)
        save(work/"turn.json",record)
        history.append(record)
        print(t.task,idx+1,[k for k in parent if graphs[k]!=t.seed_graphs[k]],flush=True)
    attempts=[]
    for idx in range(3):
        folder=out/f"final-{idx}"
        folder.mkdir()
        changed=[k for k in parent if graphs[k]!=t.seed_graphs[k]]
        proofs,reports=zip(*(verify(t,folder,current,graphs,f"torch-{j}") for j in range(3)))
        match=confirm(t,folder,t.seed,current,aa) if changed else None
        failed=reject(changed,match["decision"]) if match else set()
        attempts.append(dict(checks=proofs,match=match,rejected=sorted(failed)))
        if not failed:
            break
        parent,graphs=parent.copy(),graphs.copy()
        for k in changed if idx else failed:
            parent[k],graphs[k]=t.start[k],t.seed_graphs[k]
        current=t.seed if graphs==t.seed_graphs else build(t,parent)
    else:
        raise ValueError("unconfirmed fallback")
    rows=final_rows(reports,list(t.dims),match["decision"] if match else None)
    for k,r in rows.items():
        r["vs_incumbent"]=r.pop("g0")
        r.pop("meets_both")
        r.update(pt_pass=pt_pass(r),changed=k in changed)
    save(out/"result.json",dict(plan=receipt(out/"plan.json"),history=history,attempts=attempts,
             final=current,selected=parent,shapes=rows,formal_performance_eligible=False))
    print(t.task,changed,sum(x["pt_pass"] for x in rows.values()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("action",choices=["freeze",*NORM])
    args=cli.parse_args()
    for task in NORM if args.action=="freeze" else (args.action,):
        trial=open_trial(args.root.resolve()/task)
        directory=trial.out/"active"
        if args.action=="freeze":
            directory.mkdir()
            save(directory/"plan.json",protocol(trial))
        else:
            run(trial,directory)
