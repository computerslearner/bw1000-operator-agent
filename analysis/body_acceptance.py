"""Independent, fail-closed aggregation of the frozen six-window release."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

from agent.backend import comparison_summary
from agent.generation import read
from agent.inherited_search import pt_pass, LABELS
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from optimization.shape_gates import assess_windows


def require(value):
    if not value:
        raise ValueError("invalid acceptance evidence")


def classify(ratios, iqrs):
    require(len(ratios)==len(iqrs)==6 and all(math.isfinite(v) and v>0 for v in ratios)
            and all(math.isfinite(v) and v>=0 for v in iqrs))
    if max(iqrs)>.10:
        return "noisy"
    if min(ratios)>1.5:
        return "pass"
    return "below" if max(ratios)<=1.5 else "crossing"


def audit(folder):
    release=folder.parent/"release.json"
    plan=read(release)
    bound(plan["code"])
    if "recovery" in plan:
        bound(plan["recovery"])
        bound(plan["initial_release"])
    require(plan["labels"]==list(LABELS) and len(plan["tasks"])==10)
    seen=set()
    checks=0
    output=[]
    for task,entry in plan["tasks"].items():
        prior=read(bound(entry["prior"]))
        ids=list(entry["dims"])
        require(len(ids)==10 and prior["final"]==entry["old"] and prior["g0"]==entry["g0"])
        groups={"g0":[]}
        if entry["changes"]:
            groups["old"]=[]
        reports=[]
        times=[]
        for i in range(6):
            item=read(folder/task/f"window-{i}.json")
            pci=item["device"]["pci_bus_id"]
            require(folder.name=="pci-"+pci.replace(":","_") and item["index"]==i and item["task"]==task
                    and item["graphs"]==entry["expected"] and item["release"]==receipt(release))
            base=read(bound(item["g0"]))
            data=read(bound(item["evaluation"]))
            require(item["evaluation"]["sha256"] not in seen)
            seen.add(item["evaluation"]["sha256"])
            require(base["device"]==data["device"]==item["device"]
                    and data["source_candidate_id"]==entry["final"] and base["source_candidate_id"]==entry["g0"]
                    and data["task_key"]==base["task_key"]==task
                    and data["status"]==base["status"]=="provisional_pass"
                    and data["source_manifest_sha256"]==entry["manifest"]
                    and all(data[k]==base[k] for k in ("plan","inputs","task_hash","timing_protocol_id",
                                                        "launch_binding","scorer_memory","tolerance_record")))
            cases=data["correctness"]["cases"]
            require([c["case_id"] for c in cases]==[c["case_id"] for c in base["correctness"]["cases"]]
                    and all(c["status"]=="provisional_pass" for c in cases))
            checks+=len(cases)
            reports.append(data)
            times.append(comparison_summary(dict(status="diagnostic_measured",timing=data["timing"],
                                                  full_shape_ids=ids))["shapes"])
            require(set(item["pairs"])==(set(groups) if i<5 else set()))
            for label,run in item["pairs"].items():
                raw=read(bound(run["report"]))
                require(run["label"]==LABELS[i] and run["report"]["sha256"] not in seen)
                seen.add(run["report"]["sha256"])
                require(raw["device"]==data["device"] and raw["cpu_affinity"]==[16]
                        and raw["inputs"]==base["inputs"] and raw["launch_binding"]==base["launch_binding"]
                        and [a["source_candidate_id"] for a in raw["input_reports"]]==
                            [entry[label],entry[label] if i<2 else entry["final"]]
                        and comparison_summary(raw)==run["summary"])
                groups[label].append(run)
        batches=[final_rows(reports[j:j+3],ids,None) for j in (0,3)]
        pairs={name:assess_windows(runs,ids)["shapes"] for name,runs in groups.items()}
        for k in ids:
            ratios=[v for b in batches for v in b[k]["pytorch"]]
            iqrs=[v for b in batches for v in b[k]["pytorch_relative_iqr"]]
            state=classify(ratios,iqrs)
            original=prior["shapes"][k]["original"] and k not in entry["changes"]
            old=pairs.get("old",{}).get(k)
            origin=("fixed" if k in entry.get("recovered",[]) else
                    "body" if k in entry["changes"] else "G0" if original else "menu")
            output.append(dict(task=task,shape=k,dims="x".join(map(str,entry["dims"][k])),pci=pci,
                     final=entry["final"],origin=entry.get("matrix_origins",{}).get(k,origin),
                     status=state,first=pt_pass(batches[0][k]),second=pt_pass(batches[1][k]),
                     old_pass=prior["shapes"][k]["pt_pass"],minimum=min(ratios),median=median(ratios),
                     maximum=max(ratios),max_iqr=max(iqrs),
                     reference_us=median(s[k]["reference"]["median_us"] for s in times),
                     final_us=median(s[k]["candidate"]["median_us"] for s in times),
                     g0_status=pairs["g0"][k]["status"],g0_min=min(pairs["g0"][k]["speedups"]),
                     old_status=old["status"] if old else "same_graph",
                     old_min=min(old["speedups"]) if old else None,
                     **{f"speed_{i+1}":v for i,v in enumerate(ratios)},
                     **{f"iqr_{i+1}":v for i,v in enumerate(iqrs)}))
    require(len(output)==100 and len(seen)==120)
    return output,checks


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    rows,count=audit(args.folder.resolve())
    with args.output.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("correctness",count,"pass",sum(r["status"]=="pass" for r in rows))
