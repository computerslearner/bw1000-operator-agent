"""Check the lineage of a screened specialization through independent paired confirmation."""
import argparse
import csv
import json
from pathlib import Path

from agent.generation import read
from agent.inherited_search import open_trial, pt_pass
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from analysis.body_acceptance import require
from analysis.body_audit import dispatch
from analysis.body_results import compare
from runner.process import save


def audit(folder):
    rec = read(folder/"result.json")
    plan = read(bound(rec["plan"]))
    bound(plan["code"])
    path = bound(plan["diagnostic"])
    diag = read(path)
    policy = read(bound(read(bound(diag["plan"]))["policy"]))
    spec = read(bound(plan["release"]))
    task, key, device = plan["task"], plan["target"], plan["device"]
    entry = spec["tasks"][task]
    old, cid = plan["old"], plan["candidate"]
    require(device==policy["device"] and task==policy["task"] and key==policy["target"])
    require(entry["final"]==old and len(diag["history"])==3)
    previous = diag["delivery"]
    for i, row in enumerate(diag["history"],1):
        turn = path.parent/f"turn-{i}"
        dispatch(turn)
        payload = json.loads(read(turn/"request.json")["messages"][-1]["content"])
        require(row==read(turn/"turn.json") and row["challenger_base"]==previous)
        require(payload["parent"]==row["model_parent"] and payload["fragment_sha256"]==row["parent_fragment"])
        if "direct" in row:
            direct = read(bound(row["direct"]["report"]))
            require([r["source_candidate_id"] for r in direct["input_reports"]]==[previous,row["candidate"]])
            require(direct["device"]==device)
        previous = row["incumbent"]
    require(previous==diag["screened"])
    winner, = [r for r in diag["history"] if r.get("candidate")==previous and r.get("direct")]
    require(rec["candidate_graphs"]==entry["expected"] | {key:winner["graph"]})
    parent = read(bound(rec["parent"]))
    checks = [read(bound(p)) for p in rec["checks"]]
    require(parent["source_candidate_id"]==old and len({p["sha256"] for p in rec["checks"]})==3)
    for report in checks:
        require(report["source_candidate_id"]==cid and report["device"]==parent["device"]==device)
        require(report["status"]==parent["status"]=="provisional_pass" and all(
            report[f]==parent[f] for f in ("inputs","task_hash","launch_binding","tolerance_record","scoring_image")))
        require([c["case_id"] for c in report["correctness"]["cases"]]==
                [c["case_id"] for c in parent["correctness"]["cases"]])
        require(all(c["status"]=="provisional_pass" for c in report["correctness"]["cases"]))
    for run in rec["pair"]["runs"]:
        raw = read(bound(run["report"]))
        require(raw["inputs"]==parent["inputs"] and raw["launch_binding"]==parent["launch_binding"])
    decision = compare(rec["pair"],old,cid,key,device["pci_bus_id"])
    require(rec["final"]==(cid if decision["status"]=="gain" else old))
    if rec["final"]==cid:
        t = open_trial(bound(entry["prior"]).parents[1])
        entry["changes"][key] = receipt(folder/"result.json")
        entry.update(final=cid,expected=rec["candidate_graphs"],manifest=t.store.load(cid).manifest_sha256)
    rows = final_rows(checks,list(entry["dims"]),None)
    require(rows[key]["pytorch"]==rec["candidate_torch"] and pt_pass(rows[key])==rec["pt_pass"])
    summary=[]
    for shape, row in rows.items():
        summary.append(dict(task=task,shape=shape,pci=device["pci_bus_id"],tested=cid,
            selected=rec["final"],status=decision["status"] if shape==key else "unchanged_graph",
            **{f"direct_{i+1}":v if shape==key else None for i,v in enumerate(decision["speedups"])},
            **{f"torch_{i+1}":v for i,v in enumerate(row["pytorch"])},
            max_iqr=max(row["pytorch_relative_iqr"]),pt_pass=pt_pass(row)))
    return spec,summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    spec,rows=audit(args.folder.resolve())
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"confirmation.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(args.out/"release.json",spec)
    print([(r["shape"],r["status"],min(r["torch_1"],r["torch_2"],r["torch_3"]),r["pt_pass"]) for r in rows])
