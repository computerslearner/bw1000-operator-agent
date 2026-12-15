"""Recheck three-window timings and direct comparisons from a device-specific body run."""
import argparse
import csv
from pathlib import Path

from agent.backend import comparison_summary
from agent.body_policy import CASES
from agent.generation import read
from agent.inherited_search import pt_pass
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from optimization.shape_gates import assess_windows


def require(condition):
    if not condition:
        raise ValueError("body evidence mismatch")


def compare(value, ref, selected, shape, pci):
    require(value["a"]==ref and value["b"]==selected)
    for run in value["runs"]:
        data=read(bound(run["report"]))
        require(data["device"]["pci_bus_id"]==pci and data["cpu_affinity"]==[16])
        ids=[ref,ref if run["label"].startswith("control") else selected]
        require([r["source_candidate_id"] for r in data["input_reports"]]==ids)
        require(comparison_summary(data)["shapes"][shape]==run["summary"]["shapes"][shape])
    decision=assess_windows(value["runs"],[shape])
    require(decision==value["decision"])
    return decision["shapes"][shape]


def verify(root,key):
    task,shape=CASES[key]
    records={}
    rows=[]
    for arm in ("feedback","blind"):
        folder=root/key/arm
        result=read(folder/"result.json")
        records[arm]=result
        plan=read(bound(result["plan"]))
        policy=read(bound(plan["policy"]))
        pci=policy["pci"]
        require(policy["task"]==task and policy["arm"]==arm and policy["target"]==shape)
        require(pci==policy["device"]["pci_bus_id"] and len(result["history"])==3)
        for i,h in enumerate(result["history"],1):
            turn=folder/f"turn-{i}"
            require(read(turn/"turn.json")==h)
            state=read(turn/"request-state.json")
            for part in ("request","response"):
                require(state[part+"_sha256"]==receipt(turn/(part+".json"))["sha256"])
        reports=[read(bound(r)) for r in result["checks"]]
        require(len({r["sha256"] for r in result["checks"]})==3)
        for report in reports:
            require(report["device"]==policy["device"] and report["task_key"]==task
                    and report["source_candidate_id"]==result["final"]
                    and report["status"]=="provisional_pass" and report["correctness"]["status"]=="provisional_pass"
                    and report["inputs"]==reports[0]["inputs"] and report["launch_binding"]==reports[0]["launch_binding"])
        row=final_rows(reports,list(result["graphs"]),None)[shape]
        require(row["pytorch"]==result["shapes"][shape]["pytorch"]
                and pt_pass(row)==result["shapes"][shape]["pt_pass"])
        item=dict(task=task,shape=shape,arm=arm,pci=pci,final=result["final"],
                  torch_min=min(row["pytorch"]),torch_pass=pt_pass(row),
                  torch_max_iqr=max(row["pytorch_relative_iqr"]),
                  candidate_round=next((h["turn"] for h in result["history"] if h.get("candidate")==result["final"]),0))
        expected=dict(g0=policy["g0"],first=result["history"][0]["incumbent"],
                      **{a:p["cid"] for a,p in policy["prior"].items()})
        for label,cid in expected.items():
            ref=result["comparisons"][label]
            if ref.get("reuse")=="anchor":
                ref=result["comparisons"]["anchor"]
            if ref.get("status")=="same_graph":
                if label in ("fixed","feedback"):
                    require(policy["prior"][label]["graph"]==result["graphs"][shape])
                elif label=="first":
                    require(result["history"][0]["expected"][shape]==result["graphs"][shape])
                else:
                    require(cid==result["final"])
                item[label+"_status"]="same_graph"
                item[label+"_min"]=None
            else:
                measured=compare(ref,cid,result["final"],shape,pci)
                item[label+"_status"]=measured["status"]
                item[label+"_min"]=min(measured["speedups"])
        rows.append(item)
    require(rows[0]["pci"]==rows[1]["pci"])
    path,=(root/key).glob("*/ablation.json")
    doc=read(path)
    for arm in records:
        require(doc["items"][arm]["result"]==receipt(root/key/arm/"result.json"))
    pair=doc["comparison"]
    if pair.get("status")=="same_graph":
        require(records["feedback"]["graphs"][shape]==records["blind"]["graphs"][shape])
        verdict=dict(status="same_graph",speedups=[])
    else:
        verdict=compare(pair,rows[1]["final"],rows[0]["final"],shape,rows[0]["pci"])
    rows[0].update(vs_blind=verdict["status"],vs_blind_min=min(verdict["speedups"],default=None))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    data=[row for key in CASES for row in verify(args.root.resolve(),key)]
    with args.output.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
