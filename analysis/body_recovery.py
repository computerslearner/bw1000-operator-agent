"""Recompute paired gains from raw reports and stage a new release without modifying the old one."""
import argparse
import csv
from pathlib import Path

from agent.body_recovery import RECOVER, build, prepare
from agent.generation import read
from agent.inherited_search import pt_pass
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from analysis.body_acceptance import require
from analysis.body_results import compare
from runner.process import save


def audit(release, root):
    spec = read(release)
    rows = []
    for task, keys in RECOVER.items():
        t, plan, edits = prepare(release, task, keys)
        path = root/task/"result.json"
        result = read(path)
        stored = read(bound(result["plan"]))
        device = stored.pop("device")
        pci = device["pci_bus_id"]
        require(root.name==pci.replace(":","_") and stored==plan)
        entry = spec["tasks"][task]
        checks = [read(bound(ref)) for ref in result["checks"]]
        require(len({p["sha256"] for p in result["checks"]})==3)
        parent, trial = (read(bound(result[s])) for s in ("parent","trial"))
        require(parent["source_candidate_id"]==plan["old"] and
                trial["source_candidate_id"]==plan["candidate"])
        require(all(c["source_candidate_id"]==result["final"] for c in checks))
        fields = ("inputs","task_hash","launch_binding","scoring_image","timing_protocol_id","tolerance_record")
        for report in (parent, trial, *checks):
            require(report["task_key"]==task and report["device"]==device
                    and report["status"]=="provisional_pass"
                    and all(report[f]==parent[f] for f in fields)
                    and [c["case_id"] for c in parent["correctness"]["cases"]]==
                        [c["case_id"] for c in report["correctness"]["cases"]]
                    and all(c["status"]=="provisional_pass" for c in report["correctness"]["cases"]))
        stats = final_rows(checks,list(t.dims),None)
        promoted = {}
        for key in keys:
            pair = dict(result["pairs"],decision=result["decisions"][key])
            direct = compare(pair,plan["old"],plan["candidate"],key,pci)
            for run in pair["runs"]:
                raw = read(bound(run["report"]))
                require(raw["inputs"]==parent["inputs"] and raw["launch_binding"]==parent["launch_binding"])
            status = direct["status"]
            if status=="gain":
                promoted[key] = edits[key]
                entry["changes"][key] = receipt(path)
            row = stats[key]
            require(result["summary"][key]==dict(**direct,torch=row["pytorch"],
                                                  iqr=row["pytorch_relative_iqr"],pt_pass=pt_pass(row)))
            rows.append(dict(task=task,shape=key,pci=pci,origin="fixed",status=status,
                             old=plan["old"],candidate=plan["candidate"],final=result["final"],
                             **{f"direct_{i+1}":v for i,v in enumerate(direct["speedups"])},
                             **{f"torch_{i+1}":v for i,v in enumerate(row["pytorch"])},
                             max_iqr=max(row["pytorch_relative_iqr"]),pt_pass=pt_pass(row),
                             evidence=receipt(path)["sha256"]))
        require(list(promoted)==result["promoted"] and build(t,plan["old"],promoted)==result["final"])
        expected = plan["before"] | {k:plan["targets"][k] for k in promoted}
        require(expected==result["graphs"])
        entry.update(final=result["final"],expected=expected,recovered=list(promoted),
                     manifest=t.store.load(result["final"]).manifest_sha256)
    spec.update(recovery=receipt(Path(__file__)),initial_release=receipt(release))
    return spec, rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    spec,rows=audit(args.release.resolve(),args.folder.resolve())
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"recovery.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(args.out/"release.json",spec)
    print([(r["task"],r["shape"],r["status"],r["pt_pass"]) for r in rows])
