"""Combine winning ReduceSum branches and measure the actual compiled dispatch."""
import argparse
import time
from pathlib import Path

from agent.reduce_search import check_baseline, compare, evaluate, read
from agent.source_scoring import bound, receipt, stage
from optimization.jobs import device_slot
from runner.device import verify_assigned_device
from runner.process import save


def confirm(search, out):
    plan = read(search / "plan.json")
    m = read(bound(plan["baseline"]))
    base, package = check_baseline(m)
    result = read(search / "result.json")
    state = result["state"]
    g0 = result["pool"]["g0"]
    if (m["candidate"] != g0 or state["spec"]["baseline"] != m["timed"]
            or verify_assigned_device()["pci_bus_id"] != m["pci"]):
        raise ValueError("incompatible baseline")
    winners = result["pool"]["best"]
    options = {r["candidate"]: r for r in map(read, search.glob("*/changes.json"))}
    choices = {s: options[c]["choices"][s] for s, c in winners.items() if c != g0}
    if not choices:
        raise ValueError("no qualified branches to combine")
    out.mkdir(parents=True)
    save(out / "plan.json", {"search": receipt(search / "result.json"), "choices": choices,
                            "g0": g0, "target": 1.5, "scope": "v2 development only"})
    state["started"] = time.time()
    state["spec"]["limits"]["wall"] = 1800
    with device_slot(wait_seconds=60) as slot:
        cid = evaluate(state, out / "dispatch", package, choices, slot)
        if cid is None:
            raise ValueError("combined source failed correctness")
        decision = compare(state, out / "confirmation", g0, cid, winners.keys(), slot)
        pytorch = {}
        for name, candidate in (("baseline", g0), ("dispatch", cid)):
            reports, speeds = [], {s: [] for s in winners}
            for i in range(3):
                args = ["--task", "reduce_sum_v1", "--scope", "all", "--candidate-id", candidate]
                for key, value in base["plan"].items():
                    args.extend(["--" + key, str(value)])
                path, r = stage(state, out / "pytorch" / name, f"window-{i+1}",
                                "runner.evaluate", args, [candidate], slot)
                if (r["source_candidate_id"] != candidate or r["status"] != "provisional_pass"
                        or len(r["correctness"]["cases"]) != 26 or any(r[k] != base[k] for k in
                        ("inputs", "task_hash", "timing_protocol_id", "device", "scoring_image"))):
                    raise ValueError("failed independent PyTorch window")
                reports.append(receipt(path))
                for row in r["timing"]["shapes"]:
                    speeds[row["shape_id"]].append(row["wall_speedup"])
            if any(len(values) != 3 for values in speeds.values()):
                raise ValueError("incomplete PyTorch coverage")
            pytorch[name] = {"reports": reports, "speedups": speeds}
    stable = all(r["status"] in ("gain", "flat") for r in decision["shapes"].values())
    improved = stable and any(r["status"] == "gain" for r in decision["shapes"].values())
    summary = {"candidate": cid, "g0": g0, "decisions": decision, "pytorch": pytorch,
               "development_gain": improved, "formal_performance_eligible": False,
               "holdout_tested": False}
    save(out / "result.json", summary)
    print(cid, improved, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("search", type=Path)
    cli.add_argument("out", type=Path)
    options = cli.parse_args()
    confirm(options.search.resolve(), options.out.resolve())
