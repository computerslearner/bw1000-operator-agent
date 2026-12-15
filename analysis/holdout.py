"""Recompute all transfer decisions from the three raw paired wall-time windows."""
import argparse
import csv
from pathlib import Path

from agent.backend import comparison_summary
from agent.generation import read
from agent.source_scoring import bound,receipt


def score(rows):
    if len(rows)!=3:
        raise ValueError("incomplete transfer windows")
    ratios,iqrs=[],[]
    for row in rows:
        if len(row["checks"])!=3 or len(row["hashes"])!=3:
            raise ValueError("missing correctness or input evidence")
        sample=row["timing"]
        if row["checks"]!=["provisional_pass"]*3:
            if sample is not None:
                raise ValueError("incorrect candidate was timed")
            continue
        data=comparison_summary(dict(status="diagnostic_measured",full_shape_ids=["case"],
                                timing=dict(shapes=[dict(sample,shape_id="case")])))
        ratio=data["shapes"]["case"]["speedup"]
        if sample["wall_speedup"]!=ratio:
            raise ValueError("wall ratio mismatch")
        ratios.append(ratio)
        iqrs.append(data["max_relative_iqr"])
    correct=len(ratios)==3
    return dict(correct=correct,torch=ratios,iqr=iqrs,
                passed=correct and min(ratios)>1.5 and max(iqrs)<=.10)


def evaluate(out):
    plan=read(out/"plan.json")
    release=read(bound(plan["release"]))
    device=read(out/"device.json")
    if (device["name"]!="BW1000_H" or plan["windows"]!=3 or len(plan["tasks"])!=10
            or set(plan["tasks"])!=set(release["tasks"])):
        raise ValueError("incomplete transfer plan")
    table=[]
    for task,item in plan["tasks"].items():
        entry=release["tasks"][task]
        bound(item["reference"])
        path=out/task
        record=read(path/"result.json")
        keys=set(item["cases"])
        if (entry["final"]!=item["anchor"] or len(keys)!=5 or record["device"]!=device
                or bound(record["plan"])!=out/"plan.json" or len(record["windows"])!=3
                or set(record["rows"])!=keys or len(item["routes"])!=5):
            raise ValueError("incorrect transfer binding")
        windows=[]
        for i,ref in enumerate(record["windows"]):
            folder=path/f"window-{i}"
            data=read(bound(ref))
            request=folder/"request.json"
            if (bound(ref)!=folder/"output/result.json" or data["device"]!=device
                    or receipt(request)["sha256"]!=data["request"] or set(data["rows"])!=keys
                    or read(request)!=dict(task=task,seed=37201+i,cases={k:v["shape"] for k,v in item["cases"].items()})
                    or windows and any(data[k]!=windows[0][k] for k in ("launch","package"))):
                raise ValueError("window drift")
            windows.append(data)
        for anchor,dims in item["routes"].items():
            key="x".join(map(str,dims))
            if dims in entry["dims"].values() or anchor not in entry["dims"] or key not in keys:
                raise ValueError("not a fresh shape")
            raw=[w["rows"][key] for w in windows]
            if len({tuple(r["hashes"][-1]) for r in raw})!=3:
                raise ValueError("uniform samples were reused")
            values=score(raw)
            if values!=record["rows"][key]:
                raise ValueError("transfer decision mismatch")
            table.append(dict(task=task,anchor=anchor,dims=key,correct=values["correct"],
                passed=values["passed"],torch_min=min(values["torch"],default=None),
                max_iqr=max(values["iqr"],default=None),candidate=item["candidate"],
                **{f"window_{i+1}":(r["timing"] or {}).get("wall_speedup") for i,r in enumerate(raw)}))
    return table


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("csv",type=Path)
    args=cli.parse_args()
    rows=evaluate(args.out.resolve())
    with args.csv.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(r["correct"] for r in rows),sum(r["passed"] for r in rows))
