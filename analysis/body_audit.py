"""Offline audit of original schedule dispatches and body decisions, without model calls."""
import argparse
from collections import Counter
from pathlib import Path

from agent.body_policy import CASES
from agent.generation import read
from agent.schedule_policy import available, validate
from agent.schedule_search import Trial
from agent.source_scoring import bound, receipt
from analysis.body_replay import check_dispatch, counterexample
from optimization.body_edit import launch, rewrite, signature, split_region
from optimization.body_probes import preflight


def require(value, message):
    if not value:
        raise ValueError(message)


def dispatch(folder):
    state = read(folder/"request-state.json")
    require(state["status"] in ("parsed", "invalid_response"), "unfinished dispatch")
    for key in ("request","response"):
        require(receipt(folder/(key+".json"))["sha256"] == state[key+"_sha256"], "changed "+key)


def audit(root, bodies):
    result = Counter()
    for path in sorted(root.glob("*/model/result.json")):
        t = Trial(root, path.parents[1].name)
        turns = []
        for i in range(1,4):
            work = path.parent/f"turn-{i}"
            dispatch(work)
            row = read(work/"turn.json")
            decision = read(bound(row["model"]))
            require(decision["decision"]["routes"] == row["routes"], "wrong decision")
            validate(row["routes"],available(t.task,t.dims,turns))
            require(t.build(row["routes"]) == row["candidate"], "changed schedule")
            require(set(row["graphs"]) == set(t.dims) and all(
                k in row["routes"] or row["graphs"][k]==t.graphs[k] for k in t.dims), "scope")
            turns.append(row)
            result.update(schedules=1, positions=len(t.dims))
        for key,(task,target) in CASES.items():
            if t.task != task:
                continue
            for arm in ("blind","feedback"):
                folder = bodies/key/arm
                plan = read(folder/"plan.json")
                require((plan["g0"],plan["task"],plan["target"],plan["arm"]) ==
                        (t.g0,task,target,arm), "body origin")
                source = t.store.load(plan["anchor"]).files["generated.py"].decode()
                dims = t.dims[target]
                part = split_region(source,dims)
                require(part["sha256"] == plan["body_hash"], "anchor bytes")
                seen = set()
                for i in range(1,4):
                    work = folder/f"turn-{i}"
                    dispatch(work)
                    row = read(work/"turn.json")
                    result.update(bodies=1, direct=int("direct" in row))
                    if "proposal" not in row:
                        result.update(malformed=1)
                        continue
                    p = row["proposal"]
                    tile = row.get("tile",launch(part)[:3] if key!="layer" else None)
                    try:
                        sig = signature(p["body"],p["threads"],tile)
                        if sig in seen:
                            result.update(repeat=1)
                        seen.add(sig)
                        code = rewrite(source,dims,part["sha256"],p["body"],p["threads"],tile)
                        preflight(key,p["body"],tile,dims)
                    except (ValueError,SyntaxError,TypeError) as exc:
                        require("direct" not in row, "rejected timed program: "+str(exc))
                        result.update(rejected=1)
                        continue
                    if counterexample(key,p["body"],tile,dims):
                        require("direct" not in row,"false probe on timed program")
                        result.update(counterexample=1)
                    cid = row.get("candidate") or row.get("rejected")
                    if cid:
                        actual = t.store.load(cid).files["generated.py"].decode()
                        require(code.rstrip()==actual.rstrip(), "body replay")
                        check_dispatch(source,actual,t.dims,target)
                        result.update(verified=1)
    require((result["schedules"],result["positions"],result["bodies"])==(30,300,30),"incomplete")
    return dict(result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("schedules",type=Path)
    cli.add_argument("bodies",type=Path)
    args=cli.parse_args()
    print(audit(args.schedules.resolve(),args.bodies.resolve()))
