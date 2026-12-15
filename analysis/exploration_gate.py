"""Offline accounting for the five paired development sequences. No promotion here."""
import argparse
import json
from collections import Counter
from pathlib import Path

from agent.backend import comparison_summary
from agent.exploration import validate_checkpoint
from agent.generation import read
from agent.source_scoring import bound
from optimization.exploration_policy import DEVELOPMENT, TARGETS
from optimization.matrix_exploration import next_parent


def audit(out,key,arm):
    result = read(out/"result.json")
    if bound(result["plan"])!=out/"plan.json":
        raise ValueError("cross-run plan")
    plan = read(out/"plan.json")
    if ((plan["key"],plan["arm"])!=(key,arm) or (plan["task"],plan["shape"])!=TARGETS[key]
            or len(result["turns"])!=3 or plan["rounds"]!=3):
        raise ValueError("wrong target or budget")
    entry = read(bound(plan["release"]))["tasks"][plan["task"]]
    base,shape = plan["base"],plan["shape"]
    if entry["final"]!=base or entry["g0"]!=plan["g0"]:
        raise ValueError("wrong release")
    history = []
    graphs = {base:entry["expected"][shape]}
    for i,ref in enumerate(result["turns"],1):
        work = out/f"turn-{i}"
        if bound(ref)!=work/"turn.json":
            raise ValueError("wrong turn")
        row = read(bound(ref))
        validate_checkpoint(row,row["context"],work)
        parent,leader = next_parent(base,history,arm)
        if (row["parent"],row["opponent"],row["parent_graph"])!=(parent,leader,graphs[parent]):
            raise ValueError("wrong parent")
        if row["phase"]=="timed":
            report = read(bound(row["evaluation"]))
            pair = read(bound(row["direct"]))
            if (report["status"]!="provisional_pass" or report["device"]!=plan["device"]
                    or pair["device"]!=plan["device"] or pair["inputs"]!=report["inputs"]
                    or report["source_candidate_id"]!=row["candidate"]
                    or [r["source_candidate_id"] for r in pair["input_reports"]]!=[leader,row["candidate"]]
                    or row["graph"] in graphs.values()):
                raise ValueError("unverified timing")
            values = comparison_summary(pair)["shapes"][shape]
            if values["speedup"]!=row["stats"]["vs_base"]:
                raise ValueError("speed changed")
            graphs[row["candidate"]] = row["graph"]
        history.append(row)
    if next_parent(base,history,arm)[1]!=result["screened"]:
        raise ValueError("wrong screened program")
    return plan,history


def summarize(sequences):
    if set(sequences)!={(key,arm) for key in DEVELOPMENT for arm in ("blind","feedback")}:
        raise ValueError("expected five paired targets")
    phases,origins,families = Counter(),Counter(),set()
    third = structural = compiled = challenges = profiles = 0
    for (key,arm),history in sequences.items():
        if len(history)!=3:
            raise ValueError("incomplete trajectory")
        count = 0
        changed = False
        for row in history:
            phase = row["phase"]
            if (row["model_calls"]!=1 or row["compilations"] not in (0,1)
                    or row["challenges"]!=int(phase=="timed") or row["challenges"]>row["compilations"]
                    or phase not in {"parse","compile","correctness","timed","duplicate"}):
                raise ValueError("invalid counters")
            phases[phase] += 1
            compiled += row["compilations"]
            challenges += row["challenges"]
            count += len(row.get("profiles",[]))
            if phase=="timed":
                origins[row["origin"]] += 1
                if row["structural"] and row["origin"] in ("mixed","model_source"):
                    changed = True
        if count not in (0,2) or (arm=="blind" and count):
            raise ValueError("profile budget or blind group violation")
        profiles += count
        third += history[-1]["phase"]=="timed"
        if changed:
            structural += 1
            families.add("normalization" if key=="layer" else "matrix")
    passed = (phases["timed"]>=20 and phases["duplicate"]<=4 and third>=5
              and structural>=5 and len(families)==2)
    return dict(phases=dict(phases),origins=dict(origins),third=third,structural=structural,
                families=sorted(families),attempts=compiled,challenges=challenges,profiles=profiles,
                model_calls=sum(phases.values()),development_pass=passed,formal_performance_eligible=False)


def evaluate(out):
    sequences = {}
    common = None
    for key in DEVELOPMENT:
        for arm in ("blind","feedback"):
            plan,history = audit(out/key/arm,key,arm)
            identity = [plan[k] for k in ("model","release","device","code")]
            if common is not None and common!=identity:
                raise ValueError("inconsistent experiment conditions")
            common = identity
            sequences[key,arm] = history
    return summarize(sequences)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    print(json.dumps(evaluate(cli.parse_args().out.resolve()),indent=2))
