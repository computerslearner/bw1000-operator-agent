"""Lock the selected sources before opening the preregistered development holdout."""
import argparse
from pathlib import Path

from agent.reduce_budget import context, validate_plan
from agent.reduce_search import read, evaluate, compare
from agent.source_scoring import bound, receipt
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, container, run_container
from optimization.jobs import device_slot
from optimization.reduce_variants import WIDE
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save
from runner.reduce_quality import validate_quality


def select(result, prior):
    if result["pool"]["g0"] != prior or set(result["pool"]["best"]) != set(WIDE):
        raise ValueError("incompatible inherited choices")
    variants = {h["candidate"]: h for h in result["history"] if h["status"] == "measured"}
    selected = {}
    for shape, cid in result["pool"]["best"].items():
        if cid == prior:
            continue
        event = variants[cid]
        if shape in event.get("rollback", ()) or event["shapes"][shape]["status"] != "gain":
            raise ValueError("branch has no gain")
        selected[shape] = event["choice"]
    return selected


def audit(out, cases, g0, cid, base, slot):
    packages = [compile_package(out / key, CandidateStore().load(key), base, 240, slot, cases=cases)
                for key in (g0, cid)]
    original, candidate = map(read, packages)
    if original["cases"] != candidate["cases"]:
        raise ValueError("unknown dimensions did not use exact G0 fallback")
    return dict(check_package(out,cases,cid,base,slot,packages[1]),fallback_equal=True)


def check_package(out, cases, cid, base, slot, package):
    work = out / "worker"
    output = out / "output"
    output.mkdir(parents=True)
    cmd, bind = container(work, memory="16g")
    cmd.extend(["--env", f"PYTHONPATH={ROOT}"])
    binding = base.get("launch_binding")
    if binding is not None:
        import json
        cmd.extend(["--env", "HLK_PREPARED_LAUNCH_BINDING=" + json.dumps(binding)])
    bind(ROOT / "runner/reduce_quality.py", "/quality.py")
    bind(package, "/package.json")
    bind(output, "/output", readonly=False)
    run_container(work, cmd, ["/quality.py", "/package.json", "/output/result.json"], 240, slot)
    data = read(output / "result.json")
    if data["device"] != base["device"]:
        raise ValueError("holdout mismatch")
    passed = validate_quality(data, digest(package), base["device"]["pci_bus_id"],
                              cases, holdout=True, launch_binding=binding)
    return {"source": cid, "passed": passed, "checks": data["count"],
            "report": receipt(output / "result.json")}


def run(root):
    import time

    plan = read(root / "plan.json")
    validate_plan(plan)
    start, original, inherited, prior, _, _, branches = context(plan)
    base = read(bound(start["timed"]))
    results = {}
    for arm in ("fixed", "agent"):
        result = read(root / arm / "result.json")
        if read(bound(result["plan"])) != plan or len(result["history"]) != plan["budget"]:
            raise ValueError("unfinished or incompatible trial")
        results[arm] = result
    out = root / "final"
    out.mkdir()
    choices = {a:select(r, prior) for a,r in results.items()}
    save(out / "selection.json", {"choices": choices, "plan": receipt(root / "plan.json")})
    winners = {}
    with device_slot(wait_seconds=60) as slot:
        for arm, wide in choices.items():
            winners[arm] = prior
            if not wide:
                continue
            state = results[arm]["state"]
            state["started"] = time.time()
            state["spec"]["limits"]["wall"] = 1800
            work = out / arm
            cid = evaluate(state, work, original, branches, slot, wide=wide, inherited=inherited)
            if not cid:
                continue
            all_shapes = [r["shape_id"] for r in base["timing"]["shapes"]]
            checks = [compare(state, work / c, c, cid, all_shapes, slot)["shapes"]
                      for c in (start["candidate"], prior)]
            if (all(r["status"] in ("flat", "gain") for check in checks for r in check.values())
                    and all(check[k]["status"] == "gain" for k in wide for check in checks)
                    and all(checks[0][k]["status"] == "gain" for k in branches)):
                winners[arm] = cid
        save(out / "locked.json", winners)
        cases = {f"{m}x{n}": {"key":f"{m}x{n}", "shape":[m,n],
                 "io":[[[m,n],"float16"],[[m,1],"float32"]]} for m,n in plan["holdout"]}
        if len(cases) != 6 or cases.keys() & original["cases"].keys():
            raise ValueError("overlapping or incomplete holdout")
        reports = [audit(out / cid, cases, start["candidate"], cid, base, slot)
                   for cid in sorted(set(winners.values()))]
    passed = all(r["passed"] for r in reports)
    save(out / "result.json", {"selected":winners, "reports":reports, "passed":passed,
                                "formal_performance_eligible":False})
    if not passed:
        raise ValueError("locked selection failed holdout quality")
    print([(r["source"][:12], r["passed"], r["checks"]) for r in reports])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
