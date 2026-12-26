"""Rebuild the chosen dispatch and compare against fresh G0, previous release and PyTorch."""
import argparse
import time

from agent.reduce_holdout import audit
from agent.reduce_search import check_baseline, compare, evaluate, read
from agent.source_scoring import bound, receipt, stage
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save


def confirm(root, *, adaptive=None):
    m = read(root / "start/baseline.json")
    base, original = check_baseline(m)
    prior = read(root / "transfer/result.json")
    search = root / "rows" if adaptive is None else adaptive
    trial = read(search / "result.json")
    plan = read(search / "plan.json")
    state = trial["state"]
    if (verify_assigned_device() != base["device"] or read(bound(plan["start"])) != m
            or state["spec"]["baseline"] != m["timed"] or plan["parent"] != prior["candidate"]):
        raise ValueError("changed baseline or device")
    out = root / "final" if adaptive is None else adaptive / "final"
    out.mkdir()
    state["started"] = time.time()
    shapes = [r["shape_id"] for r in base["timing"]["shapes"]]
    g0 = m["candidate"]
    previous = prior["previous"]
    selected = trial["selected"]
    for key, value in selected.items():
        if not any(h["status"] == "measured" and h["mapping"].get(key) == value
                   and h["shapes"].get(key, {}).get("status") == "gain" for h in trial["history"]):
            raise ValueError("missing branch evidence")
    with device_slot(wait_seconds=60) as slot:
        cid = evaluate(state, out / "build", original, prior["branches"], slot,
                       wide={**prior["wide"], **selected})
        if not cid:
            raise ValueError("combined source failed")
        check = compare(state, out / "g0", g0, cid, shapes, slot)
        expected = set(prior["branches"]) | set(prior["wide"]) | set(selected)
        stable = all(v["status"] == ("gain" if k in expected else "flat")
                     for k, v in check["shapes"].items())
        incremental = None
        if adaptive is not None and cid != prior["candidate"]:
            incremental = compare(state, out / "parent", prior["candidate"], cid, shapes, slot)
            stable = stable and all(v["status"] == ("gain" if k in selected else "flat")
                                    for k,v in incremental["shapes"].items())
        args = ["--task", base["task_key"], "--scope", "all"]
        for key, val in base["plan"].items():
            args.extend(["--" + key, str(val)])
        reports = {}
        for source in (previous, g0, cid):
            reports[source] = []
            for i in range(1 if source == previous else 3):
                path, r = stage(state, out / source, str(i), "runner.evaluate",
                                args + ["--candidate-id", source], [source], slot)
                if (r["source_candidate_id"] != source or r["status"] != "provisional_pass"
                        or len(r["correctness"]["cases"]) != 26 or any(r[k] != base[k] for k in
                        ("inputs","device","task_hash","timing_protocol_id","scoring_image","launch_binding"))):
                    raise ValueError("invalid evaluation")
                reports[source].append(receipt(path))
            state["candidates"][source] = {"evaluation": reports[source][0]}
        against_old = compare(state, out / "previous", previous, cid, shapes, slot)
        save(out / "locked.json", {"candidate": cid, "stable": stable, "reports": reports})
        cases = {f"{m}x{n}": {"key": f"{m}x{n}", "shape": [m,n],
                 "io": [[[m,n],"float16"], [[m,1],"float32"]]} for m,n in plan["holdout"]}
        if len(cases) != 6 or cases.keys() & original["cases"].keys():
            raise ValueError("invalid holdout")
        holdout = audit(out / "holdout", cases, g0, cid, base, slot)
    result = dict(g0=g0, candidate=cid, previous=previous, reports=reports, versus_g0=check,
                  versus_parent=incremental,
                  versus_previous=against_old, holdout=holdout, formal_performance_eligible=False,
                  development_gain=stable and holdout["passed"])
    save(out / "result.json", result)
    print(cid, result["development_gain"], flush=True)
    if not holdout["passed"]:
        raise ValueError("holdout failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root")
    cli.add_argument("--adaptive", help="independent adaptive search output directory")
    args = cli.parse_args()
    confirm((ROOT / args.root).resolve(), adaptive=(ROOT / args.adaptive).resolve() if args.adaptive else None)
