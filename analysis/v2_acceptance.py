"""Rebuild the ten-operator development results from bound full-call measurements."""
import argparse
import csv
from pathlib import Path
from statistics import median

from agent.generation import read
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows, screen
from optimization.shape_registry import load_shape_spec, task_shapes


def audit(folder):
    key = folder.name
    result = read(folder/"result.json")
    spec = read(bound(result["plan"]))
    campaign = read(bound(result["campaign"]))
    original = read(folder/"start/baseline.json")
    base = read(bound(original["timed"]))
    generation = read(bound(original["generation"]))
    g0, selected = result["g0"], result["selected"]
    if (generation["id"] != spec["starts"][key]["run"] or generation["status"] != "provisional_pass"
            or generation["origin"] != "model" or base["task_key"] != key or base["source_candidate_id"] != g0
            or campaign["baseline"] != g0 or campaign["used"]["model"] < 1
            or campaign["pending"] is not None or original["candidate"] != g0
            or campaign["used"] != result["used"] or result["formal_performance_eligible"]):
        raise ValueError("incomplete run or source mismatch: "+key)
    shapes = task_shapes(key)
    ids = [r["shape_id"] for r in shapes]
    decision = None
    for cid, row in result["candidates"].items():
        runs = read(bound(row["evidence"]))["runs"]
        for run in runs:
            bound(run["report"])
        evaluation = screen(runs, ids)
        if any(row[k] != v for k, v in evaluation.items()):
            raise ValueError("candidate decision changed")
        if cid == selected:
            if not evaluation["usable"]:
                raise ValueError("selected candidate failed")
            decision = evaluation["decision"]
    if (selected != g0 and not decision) or len({r["sha256"] for r in result["final"]}) != 3:
        raise ValueError("missing independent checks")
    reports = [read(bound(r)) for r in result["final"]]
    cases = len(base["correctness"]["cases"])
    for r in reports:
        if (r["source_candidate_id"] != selected or r["status"] != "provisional_pass"
                or len(r["correctness"]["cases"]) != cases
                or any(x["status"] != "provisional_pass" for x in r["correctness"]["cases"])
                or any(r[k] != base[k] for k in ("device", "task_hash", "inputs", "plan", "launch_binding",
                                                   "scoring_image", "scorer_memory", "timing_protocol_id"))):
            raise ValueError("inconsistent final evidence")
    rows = final_rows(reports, ids, decision)
    if rows != result["shapes"]:
        raise ValueError("final times differ")
    for shape in shapes:
        sid = shape["shape_id"]
        row = rows[sid]
        timings = [next(t for t in r["timing"]["shapes"] if t["shape_id"] == sid) for r in reports]
        if any(t["values"] != shape["values"] or t["axes"] != shape["axes"] for t in timings):
            raise ValueError("dimensions changed")
        def latency(side):
            return round(median(t[side]["wall_group_mean_us"]["median_us"] for t in timings), 5)
        ratios = row["pytorch"]
        stable = max(row["pytorch_relative_iqr"]) <= .1
        yield dict(task=key, shape=sid, axes="x".join(shape["axes"]), dims="x".join(map(str,shape["values"])),
                   pci=base["device"]["pci_bus_id"], generation=generation["id"], generation_calls=generation["model_calls"],
                   optimizer_calls=result["used"]["model"], candidates=len(result["candidates"]),
                   cases_per_run=cases, g0=g0, selected=selected, status=row["status"],
                   torch_us=latency("reference"), selected_us=latency("candidate"),
                   **{"vs_torch_"+str(i+1):round(n,6) for i,n in enumerate(ratios)},
                   **{"vs_g0_"+str(i+1):round(n,6) if n is not None else None
                      for i,n in enumerate(row["g0"] or [None]*3)},
                   torch_max_relative_iqr=round(max(row["pytorch_relative_iqr"]),6),
                   torch_stable=stable, torch_pass=stable and min(ratios)>=1.5, both_pass=row["meets_both"],
                   result_sha256=receipt(folder/"result.json")["sha256"])


def collect(root):
    rows = []
    for task in load_shape_spec()["tasks"]:
        key = task["task_key"]
        sub = "matrix-memory" if key.startswith("matmul") else (
            "recovery" if key in ("layernorm_compat_v1","add_relu_fp16_v1") else "")
        rows.extend(audit(root/sub/key))
    if len(rows) != 100 or len({r["pci"] for r in rows}) != 1:
        raise ValueError("expected 100 rows on one physical card")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("csv", type=Path)
    args = cli.parse_args()
    records = collect(args.root.resolve())
    with args.csv.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
