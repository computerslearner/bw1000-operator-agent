"""Evaluate a locked L04 branch at six new row counts; never feed back into search."""
import argparse
from pathlib import Path

from agent.reduce_search import read, check_baseline
from agent.source_scoring import bound, receipt
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, container, run_container
from optimization.jobs import device_slot
from optimization.reduce_panel import geometry, summary
from optimization.shape_gates import assess_windows
from runner.device import verify_assigned_device
from runner.process import save


def check_graphs(original, candidate):
    if set(original) != set(geometry()) or set(candidate) != set(original):
        raise ValueError("unexpected geometry")
    for key, row in geometry().items():
        actual = candidate[key]
        call, = actual["graph"]["calls"]
        if (actual["io"] != row["io"] or actual == original[key] or call["symbol"] != "stream_kernel"
                or call["grid"] != [row["shape"][0],1,1] or call["block"] != [64,1,1]):
            raise ValueError("new row count did not use the folded kernel")


def run(root, search, *, retry=False):
    from agent.reduce_holdout import check_package
    start = read(root/"start/baseline.json")
    base, _ = check_baseline(start)
    result = read(search/"final/result.json")
    trial = read(search/"result.json")
    locked = read(search/"final/build/changes.json")
    if (verify_assigned_device() != base["device"] or result["g0"] != start["candidate"]
            or locked["candidate"] != result["candidate"] or not result["holdout"]["passed"]
            or not trial["selected"].get("L04","").startswith("stream_fold_")
            or locked["wide"]["L04"] != trial["selected"]["L04"]
            or read(bound(read(search/"plan.json")["start"])) != start):
        raise ValueError("expected a locked, verified fold candidate")
    out = search/("panel-repeat" if retry else "panel")
    out.mkdir()
    cases = geometry()
    save(out/"plan.json",dict(cases=cases,locked=receipt(search/"final/result.json"),
                             sources=[result["g0"],result["candidate"]]))
    with device_slot(wait_seconds=60) as slot:
        packages = [compile_package(out/key,CandidateStore().load(key),base,240,slot,cases=cases)
                    for key in (result["g0"],result["candidate"])]
        check_graphs(*(read(p)["cases"] for p in packages))
        quality = [check_package(out/side, cases, package.stem, base, slot, package)
                   for side,package in zip(("original","candidate"),packages)]
        save(out/"quality.json",quality)
        rejected = {c["shape"] for q in quality for c in read(bound(q["report"]))["checks"]
                    if not c["passed"]}
        eligible = sorted(set(cases)-rejected)
        save(out/"eligible.json",eligible)
        if not eligible:
            raise ValueError("no correct pair")
        runs = []
        for label in ("control-1","control-2","screen","confirm-1","confirm-2"):
            folder = out/label
            pair = [packages[0],packages[0] if label.startswith("control") else packages[1]]
            output = folder/"output"
            output.mkdir(parents=True)
            cmd, bind = container(folder,memory="4g")
            bind(pair[0],"/left.json")
            bind(pair[1],"/right.json")
            bind(out/"eligible.json","/eligible.json")
            bind(output,"/out",readonly=False)
            run_container(folder,cmd+["--cpuset-cpus","16"],["-m","optimization.reduce_panel"],180,slot)
            path = output/"pair.json"
            data = read(path)
            if (data["device"] != base["device"] or data["launch"] != base["launch_binding"]
                    or data["packages"] != [receipt(p)["sha256"] for p in pair]):
                raise ValueError("unbound panel worker")
            runs.append(dict(label=label,report=receipt(path),summary=summary(data,eligible)))
        decision = assess_windows(runs,eligible)
        save(out/"result.json",dict(quality=quality,runs=runs,decision=decision,rejected=sorted(rejected),
                                     formal_performance_eligible=False))
        print({k:v["status"] for k,v in decision["shapes"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("search",type=Path)
    cli.add_argument("--retry",action="store_true")
    args = cli.parse_args()
    run(args.root.resolve(),args.search.resolve(),retry=args.retry)
