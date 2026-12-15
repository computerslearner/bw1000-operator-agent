"""Isolated P0 body trial. No model-generated code executes in this process."""
from pathlib import Path
from analysis import body_replay

from agent.body_prepare import CASES, arguments, attempt, scope
from agent.generation import read
from agent.inherited_search import checked_pair, controls, pt_pass, timing, verify
from agent.source_scoring import bound, receipt, stage
from agent.v2_suite import admitted, final_rows
from optimization.jobs import device_slot
from optimization.shape_gates import assess_windows
from runner.process import save


def profile(t,folder,cid):
    baseline = t.state["candidates"][cid]["evaluation"]
    with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
        path,meta = stage(t.state,folder,"trace","runner.profile",
                          ["--baseline-report",str(bound(baseline)),"--shape-id",t.target,
                           "--implementation","candidate"],[cid],slot)
    facts = read(bound(meta["analysis"]["feedback"]))
    if (meta["baseline_sha256"]!=baseline["sha256"] or facts["source_candidate_id"]!=cid
            or facts["shape_id"]!=t.target or facts["device"]!=t.base["device"]
            or facts["source_hash"]!=read(bound(baseline))["source_hash"]):
        raise ValueError("profile binding changed")
    obs = {o["name"]:o["value"] for o in facts["observations"]}
    return receipt(path),dict(shape=t.target,candidate=cid,pci=t.pci,
                              kernel_median_us=obs.get("kernel_median_us"))


def check(t,folder,base,cid):
    runs = controls(t,folder,base)
    runs += [checked_pair(t,folder,label,base,cid) for label in ("screen","confirm-1","confirm-2")]
    return dict(a=base,b=cid,runs=runs,decision=assess_windows(runs,[t.target]))


def better(summary,k):
    row = summary["shapes"][k]
    return row["speedup"]>=1.03 and all(0<=row[s]["relative_iqr"]<=.10 for s in ("reference","candidate"))


def diagnose(t,arm,history,current,trace):
    row=attempt(t,arm,history,current,trace)
    if "candidate" in row:
        source=t.store.load(row["candidate"]).files["generated.py"].decode()
        body_replay.check_dispatch(t.anchor_src,source,t.dims,t.target)
        error=body_replay.counterexample(t.key,row["proposal"]["body"],row.get("tile"),t.dims[t.target])
        if error:
            row.update(error=error,rejected=row.pop("candidate"))
    return row


def prepare_only(t,arm):
    history=[]
    for idx in range(3):
        row=diagnose(t,arm,history,t.anchor,None)
        print(t.key,arm,idx+1,row.get("error",row.get("candidate")),flush=True)
        if "candidate" in row:
            break
        history.append(row)


def search(t,arm,*,diagnostic=False):
    out,k = t.out,t.target
    if (out/"result.json").exists():
        raise ValueError("trial already finished")
    plan = dict(policy=receipt(out/"plan.json"),runner=receipt(Path(__file__)),
                probe=receipt(Path(body_replay.__file__)),
                target=k,max_requested=3,screen_floor=.03,diagnostic=diagnostic,formal_performance_eligible=False)
    if (out/"device-plan.json").exists():
        if plan!=read(out/"device-plan.json"):
            raise ValueError("device plan changed")
    else:
        save(out/"device-plan.json",plan)
    anchor=t.anchor
    start=(t.graphs if anchor==t.g0 else read(bound(t.priors["feedback"]["result"]))["graphs"])
    seen={start[k]}
    if diagnostic:
        seen.add(t.delivery_graphs[k])
    history=[]
    current=t.delivery if diagnostic else anchor
    graphs=t.delivery_graphs if diagnostic else start
    trace=None
    profiles={}
    for idx in range(3):
        work=out/f"turn-{idx+1}"
        visible = anchor if diagnostic and current==t.delivery and not t.seed_row else current
        row=diagnose(t,arm,history,visible,trace)
        if row["challenger_base"]!=current:
            raise ValueError("proposed against different incumbent")
        cid=row.get("candidate")
        row["parent"]=current
        row["base_graph"]=graphs[k]
        if cid:
            try:
                proof,data,actual=t.measure(work,"test",cid)
            except RuntimeError:
                log=work/"test-1"/("compile-"+cid)/"process.log"
                if not log.is_file() or b"Traceback" not in log.read_bytes():
                    raise
                row.update(compile_failure=receipt(log),error="compiler: "+log.read_text(errors="replace")[-540:])
            else:
                row["evaluation"]=proof
                if data["status"]!="provisional_pass":
                    row["error"]="numerical failure: "+str([r["shape_id"] for r in
                        data["correctness"]["cases"] if r["status"]!="provisional_pass"])
                elif any(actual[q]!=start[q] for q in start if q!=k):
                    row["error"]="scope violation: non-target graph changed"
                elif actual[k] in seen:
                    row["error"]="equivalent device graph"
                else:
                    seen.add(actual[k])
                    row["graph"]=actual[k]
                    row["known"]=[a for a,v in t.priors.items() if v["graph"]==actual[k]]
                    comparison=checked_pair(t,work,"challenge",current,cid)
                    row["direct"]=comparison
                    gain=better(comparison["summary"],k)
                    row["observed"]=dict(torch=timing(data)[k],
                            vs_parent=comparison["summary"]["shapes"][k]["speedup"],screened=gain)
                    if gain:
                        current,graphs=cid,actual
                    if idx<2 and arm=="feedback":
                        trace={}
                        for label,item in (("baseline",row["parent"]),("trial",cid)):
                            if item not in profiles and len(profiles)<2:
                                dest=work/label
                                dest.mkdir(exist_ok=True)
                                profiles[item]=profile(t,dest,item)
                            if item in profiles:
                                proof,obs=profiles[item]
                                row[label+"_profile"]=proof
                                trace[label]=dict(obs,graph=actual[k] if item==cid else row["base_graph"])
                            else:
                                trace[label]=dict(candidate=item,kernel_median_us=None)
                        row["trace"]=trace
        row.update(incumbent=current,expected=graphs)
        history.append(row)
        save(work/"turn.json",row)
        print(t.key,arm,idx+1,row.get("error",row.get("observed")),flush=True)

    if diagnostic:
        save(out/"diagnostic.json",dict(plan=receipt(out/"device-plan.json"),history=history,
             delivery=t.delivery,screened=current,formal_performance_eligible=False))
        return
    # Search screening is provisional. Test the selected module against the
    # original anchor independently and keep existing delivery on a failed gate.
    comparisons={}
    selected=current
    if current!=anchor:
        comparisons["anchor"]=check(t,out/"vs-anchor",anchor,current)
        if comparisons["anchor"]["decision"]["shapes"][k]["status"]!="gain":
            current,graphs=anchor,start
    checks=[verify(t,out/"final",current,graphs,f"torch-{n}") for n in range(3)]
    rows=final_rows([report for _,report in checks],list(t.dims),None)
    for r in rows.values():
        r["pt_pass"]=pt_pass(r)
        for name in ("status","g0","meets_both"):
            r.pop(name)
    others={a:(v["cid"],v["graph"]) for a,v in t.priors.items()}
    others["first"]=(history[0]["incumbent"],history[0]["expected"][k])
    others["g0"]=(t.g0,t.graphs[k])
    for label,(cid,graph) in others.items():
        if graph==graphs[k]:
            comparisons[label]=dict(status="same_graph")
        elif cid==anchor and current!=anchor:
            comparisons[label]=dict(reuse="anchor")
        else:
            comparisons[label]=check(t,out/("vs-"+label),cid,current)
    save(out/"result.json",dict(plan=receipt(out/"device-plan.json"),screened=selected,
         final=current,graphs=graphs,history=history,checks=[p for p,_ in checks],
         comparisons=comparisons,shapes=rows,formal_performance_eligible=False))
    print(t.key,arm,k,current,rows[k],flush=True)


def compare(t):
    items={}
    for arm in ("feedback","blind"):
        path=t.out.parent/arm/"result.json"
        row=read(path)
        spec=read(bound(read(bound(row["plan"]))["policy"]))
        if (spec["arm"]!=arm or spec["anchor"]!=t.anchor or spec["prior"]!=t.priors
                or spec["target"]!=t.target or spec["pci"]!=t.pci):
            raise ValueError("mismatched experiment")
        cid=row["final"]
        t.state["candidates"][cid]=dict(evaluation=row["checks"][0])
        items[arm]=dict(result=receipt(path),cid=cid,graph=row["graphs"][t.target])
    a,b=items["blind"],items["feedback"]
    verdict=(dict(status="same_graph") if a["graph"]==b["graph"] else
             check(t,t.out/"vs-blind",a["cid"],b["cid"]))
    save(t.out/"ablation.json",dict(items=items,comparison=verdict,formal_performance_eligible=False))


if __name__=="__main__":
    args=arguments()
    for key in CASES if args.key=="all" else [args.key]:
        trial=scope(args.prior,args.root,key,args.arm)
        if not (trial.out/"result.json").exists():
            search(trial,args.arm)
        if all((trial.out.parent/a/"result.json").exists() for a in ("feedback","blind")):
            if not any((trial.out.parent/a/"ablation.json").exists() for a in ("feedback","blind")):
                compare(trial)
