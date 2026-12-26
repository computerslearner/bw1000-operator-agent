"""Independently verify four-arm study records and account for all scheduled starts."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from agent.backend import comparison_summary
from agent.generation import read
from agent.source_scoring import bound
from agent.study_starts import schedule
from analysis.body_audit import dispatch
from analysis.body_results import compare
from optimization.matrix_exploration import next_parent


def require(ok):
    if not ok:
        raise ValueError("inconsistent study evidence")


def replay(path,arm,result,shape,device):
    rows=[]
    base=result["ids"]["base"]
    policy=arm.split("-")[-1]
    if policy in ("menu","fixed"):
        policy="greedy"
    refs=result["traces"][arm]
    require(len(refs)==3)
    for i,ref in enumerate(refs,1):
        folder=path/arm/f"turn-{i}"
        require(bound(ref)==folder/"turn.json")
        row=read(bound(ref))
        parent,leader=next_parent(base,rows,policy)
        require((row["parent"],row["opponent"])==(parent,leader))
        shared=i==1 and arm.startswith("shared-")
        if shared:
            original=result["traces"]["blind"][0]
            expect=dict(read(bound(original)),shared=original,model_calls=0,challenges=0,compilations=0)
            require(row==expect)
        else:
            require(row["model_calls"]==int(arm!="fixed" and row["phase"]!="exhausted"))
            require(row["challenges"]==int(row["phase"]=="timed")<=row["compilations"]<=1)
            if row["model_calls"]:
                dispatch(folder)
                for name in ("request","response"):
                    require(bound(row[name])==folder/(name+".json"))
            if arm in ("menu","fixed"):
                require(not row.get("proposal",{}).get("body"))
        if row["phase"]=="timed":
            pair=read(bound(row["direct"]))
            ev=read(bound(row["evaluation"]))
            cid=row["candidate"]
            require(result["graphs"][cid]==row["graph"] and row["correct"])
            require(ev["status"]=="provisional_pass" and ev["source_candidate_id"]==cid)
            require(pair["device"]==ev["device"]==device and pair["inputs"]==ev["inputs"])
            require([p["source_candidate_id"] for p in pair["input_reports"]]==[leader,cid])
            values=comparison_summary(pair)["shapes"][shape]
            require(row["stats"]["vs_base"]==values["speedup"])
            require(row["stats"]["iqr"]==max(values[k]["relative_iqr"] for k in ("candidate","reference")))
        for profile in row.get("profiles",[]):
            bound(profile["proof"])
        rows.append(row)
    require(next_parent(base,rows,policy)[1]==result["ids"][arm])
    if policy=="feedback":
        first=arm.replace("feedback","first")
        require(result["ids"][first]==next_parent(base,rows[:1],policy)[1])
    profiles=sum(len(r.get("profiles",[])) for r in rows)
    require(profiles in ((0,) if policy=="blind" or arm=="fixed" else (0,2)))
    return Counter({k:sum(r[k] for r in rows) for k in ("model_calls","compilations","challenges")})


def paired(result,a,b,shape,pci):
    left,right=(result["ids"][k] for k in (a,b))
    item=result["pairs"][a+"-vs-"+b]
    if result["graphs"][left]==result["graphs"][right]:
        require(item==dict(status="same_graph"))
    else:
        require(compare(item["comparison"],left,right,shape,pci)["status"]==item["status"])
    return item["status"]


def evaluate(out):
    spec=read(out/"plan.json")
    device=read(out/"device.json")
    for ref in spec["code"]+[spec["release"],spec["model"]]:
        bound(ref)
    require(len(spec["starts"])==len({r["run"] for r in spec["starts"]})==15)
    rows=[]
    for item,expected in zip(spec["starts"],schedule()):
        require(all(item[k]==v for k,v in expected.items()))
        key=item["key"]
        root=out/(key+"-"+str(item["index"]))
        start=read(root/"result.json")
        generation=read(bound(start["generation"]))
        require(generation["id"]==item["run"] and generation["task"]==item["task"])
        row=dict(key=key,index=item["index"],run=item["run"],generation_calls=generation["model_calls"],
                 status=start["status"],win=False,shared_win=False)
        rows.append(row)
        if start["status"]=="missing":
            continue
        path=root/"search"
        result=read(path/"result.json")
        basis=read(bound(result["basis"]))
        shape=item["shape"]
        g0=read(bound(start["baseline"]))
        require(g0["candidate"]==result["ids"]["g0"]==basis["g0"]==start["candidate"])
        require(basis["candidate"]==result["ids"]["base"])
        counts=Counter()
        for arm in item["arms"]+(["shared-feedback","shared-blind"] if item["shared"] else []):
            counts.update(replay(path,arm,result,shape,device))
        row.update(counts)
        row.update(g0=start["candidate"],base_graph=basis["graphs"][shape])
        pci=device["pci_bus_id"]
        row["basis_vs_g0"]=paired(result,"g0","base",shape,pci)
        for arm in ("base","fixed","menu","first","blind"):
            row["vs_"+arm]=paired(result,arm,"feedback",shape,pci)
        row["win"]=row["vs_first"]==row["vs_blind"]=="gain"
        if item["shared"]:
            for arm in ("first","blind"):
                row["shared_vs_"+arm]=paired(result,"shared-"+arm,"shared-feedback",shape,pci)
            row["shared_win"]=row["shared_vs_first"]==row["shared_vs_blind"]=="gain"
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("csv",type=Path)
    args=cli.parse_args()
    rows=evaluate(args.out.resolve())
    with args.csv.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print("wins",Counter(r["key"] for r in rows if r["win"]),"shared",sum(r["shared_win"] for r in rows))
