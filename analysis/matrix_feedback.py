"""Recheck raw matrix decisions and emit one development release; reject untested merges."""
import argparse
import csv
from pathlib import Path
from agent.generation import read
from agent.inherited_search import pt_pass
from agent.matrix_sweep import PLAIN,FUSED,frozen
from agent.source_scoring import receipt,bound
from agent.v2_suite import final_rows
from analysis.body_acceptance import require
from analysis.body_audit import dispatch
from analysis.body_results import compare
from runner.process import save


def audit(release,root):
    spec=read(release)
    rows=[]
    changed=set()
    for key in ("M04","L01","L04"):
        task=FUSED if key=="L04" else PLAIN
        folder=root/key
        result=read(folder/"result.json")
        screen=read(bound(result["screened"]))
        plan=read(bound(screen["plan"]))
        sweep=read(bound(plan["sweep"]))
        base=read(bound(sweep["plan"]))
        t,entry=frozen(release,task)
        require(base["release"]==receipt(release) and plan["device"]==base["device"]
                and plan["target"]==key and plan["task"]==task and len(screen["history"])==3)
        pci=plan["device"]["pci_bus_id"]
        parent=screen["seed"]
        measured=0
        for i,row in enumerate(screen["history"],1):
            turn=folder/f"turn-{i}"
            dispatch(turn)
            require(read(turn/"turn.json")==row and row["parent"]==parent)
            test=row.get("test",{})
            if "direct" in test:
                report=read(bound(test["direct"]["report"]))
                require(report["device"]==plan["device"] and
                        [r["source_candidate_id"] for r in report["input_reports"]]==[parent,row["candidate"]])
                measured+=int("vs_parent" in row["feedback"])
            require(row["incumbent"] in (parent,row.get("candidate")))
            parent=row["incumbent"]
        require(parent==screen["screened"])
        cid=result["final"]
        require(cid in (entry["final"],parent,screen["seed"]))
        reports=[read(bound(p)) for p in result["checks"]]
        require(len(set(p["sha256"] for p in result["checks"]))==3)
        old=read(bound(sweep["parent"]))
        for r in reports:
            require(r["device"]==plan["device"] and r["source_candidate_id"]==cid and
                    r["status"]=="provisional_pass" and r["source_manifest_sha256"]==t.store.load(cid).manifest_sha256)
            require(all(r[k]==old[k] for k in ("task_hash","inputs","timing_protocol_id","launch_binding",
                                               "tolerance_record","scoring_image")))
            require([x["case_id"] for x in r["correctness"]["cases"]]==
                    [x["case_id"] for x in old["correctness"]["cases"]])
            require(all(x["status"]=="provisional_pass" for x in r["correctness"]["cases"]))
        stats=final_rows(reports,list(t.dims),None)[key]
        require(stats==result["stats"] and result["pt_pass"]==pt_pass(stats))
        require(all(result["graphs"][s]==entry["expected"][s] for s in t.dims if s!=key))
        direct=None
        origin="unchanged"
        if cid!=entry["final"]:
            require(task not in changed and result["graphs"][key]!=entry["expected"][key])
            direct=compare(result["pairs"]["release"],entry["final"],cid,key,pci)
            require(direct["status"]=="gain")
            if cid!=screen["seed"] and screen["seed"]!=entry["final"]:
                require(compare(result["pairs"]["seed"],screen["seed"],cid,key,pci)["status"]=="gain")
            origin="sweep" if cid==screen["seed"] else "model"
            target=spec["tasks"][task]
            target["changes"][key]=receipt(folder/"result.json")
            target.setdefault("matrix_origins",{})[key]=origin
            target.update(final=cid,manifest=t.store.load(cid).manifest_sha256,expected=result["graphs"])
            changed.add(task)
        rows.append(dict(task=task,shape=key,pci=pci,origin=origin,measured=measured,requests=3,
                         tested=cid,pt_pass=pt_pass(stats),max_iqr=max(stats["pytorch_relative_iqr"]),
                         min_vs_release=min(direct["speedups"]) if direct else None,
                         **{f"torch_{i+1}":v for i,v in enumerate(stats["pytorch"])}))
    return spec,rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","root","out"):
        cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    spec,rows=audit(args.release.resolve(),args.root.resolve())
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"matrix.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(args.out/"release.json",spec)
    print(rows)
