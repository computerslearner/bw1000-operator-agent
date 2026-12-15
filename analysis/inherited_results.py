"""Recompute three-arm results, including rolled-back rows, from read-only evidence."""
import argparse
import csv
from pathlib import Path

from agent.generation import read
from agent.inherited_search import ARMS, open_trial, pt_pass
from agent.schedule_search import fingerprints
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from analysis.schedule_ablation import replay
from optimization.device_worker import CACHE


def decisions(t, comparison, a, b):
    if comparison["a"] != a or comparison["b"] != b:
        raise ValueError("comparison source mismatch")
    check = replay(comparison["runs"],t,a,b)["decision"]
    if check != comparison["decision"]:
        raise ValueError("changed comparison decision")
    return check


def credit(graph, old, status):
    if graph == old:
        return "same_graph"
    if status not in ("gain","loss","flat","unstable"):
        raise ValueError("missing direct measurement")
    return status


def audit_arm(t, name, proof):
    out = t.out/name
    if receipt(out/"result.json") != proof:
        raise ValueError("different arm")
    result = read(bound(proof))
    if (result["protocol"] != t.protocol or result["task"] != t.task or result["arm"] != name
            or result["g0"] != t.g0 or result["seed"] != t.seed or result["formal_performance_eligible"]):
        raise ValueError("arm identity")
    parent = t.seed
    if len(result["history"]) != 3:
        raise ValueError("round count")
    for i,turn in enumerate(result["history"],1):
        if read(out/f"turn-{i}"/"turn.json") != turn or turn["parent"] != parent:
            raise ValueError("broken lineage")
        if "model" in turn:
            decision = read(bound(turn["model"]))
            for key in ("request","response"):
                bound(decision[key])
        if "evaluation" in turn:
            if read(bound(turn["evaluation"]))["source_candidate_id"] != turn["candidate"]:
                raise ValueError("candidate mismatch")
        if "direct" in turn:
            report = read(bound(turn["direct"]["report"]))
            if ([item["source_candidate_id"] for item in report["input_reports"]] != [parent,turn["candidate"]]
                    or report["device"] != t.base["device"] or report["inputs"] != t.base["inputs"]):
                raise ValueError("wrong incumbent")
        parent = turn["incumbent"]
    final = result["final"]
    last = result["attempts"][-1]
    if last["candidate"] != final or last["rejected"]:
        raise ValueError("report from before rollback")
    checks = [read(bound(proof)) for proof in last["checks"]]
    if len({r["run_id"] for r in checks})!=3:
        raise ValueError("missing final windows")
    for report in checks:
        if (report["source_candidate_id"]!=final or report["status"]!="provisional_pass"
                or report["device_packages"]!=checks[0]["device_packages"]
                or [r["case_id"] for r in report["correctness"]["cases"]]!=
                   [r["case_id"] for r in t.base["correctness"]["cases"]]
                or any(report[k]!=t.base[k] for k in ("device","inputs","launch_binding","plan",
                         "shape_set_sha256","timing_protocol_id","scoring_image","task_hash","tolerance_record"))):
            raise ValueError("invalid final report")
    pkg, = [p for p in CACHE.glob("*/"+final+".json")
            if receipt(p)["sha256"]==checks[0]["device_packages"][final]]
    graphs = fingerprints(read(pkg)["cases"],t.dims)
    if graphs != result["graphs"]:
        raise ValueError("compiled graph changed")
    seed = decisions(t,last["vs_seed"],t.seed,final) if last["vs_seed"] else None
    g0 = decisions(t,result["versus"],t.g0,final)
    rows = final_rows(checks,list(t.dims),g0)
    for k,row in rows.items():
        changed = graphs[k]!=t.seed_graphs[k]
        if changed and (not seed or seed["shapes"][k]["status"]!="gain"):
            raise ValueError("unconfirmed inherited edit")
        row.update(new=changed,pt_pass=pt_pass(row),original=graphs[k]==t.graphs[k])
    if rows!=result["shapes"]:
        raise ValueError("reported metrics changed")
    return result


def rows(path):
    t = open_trial(path)
    record = read(path/"ablation.json")
    if record["protocol"]!=t.protocol or record["formal_performance_eligible"]:
        raise ValueError("protocol changed")
    arms = {name:audit_arm(t,name,record["arms"][name]) for name in ARMS}
    final = arms["feedback"]
    first = final["history"][0]
    rivals = dict(arms,first=dict(final=first["incumbent"],graphs=first["expected"]))
    direct = {}
    for name in ("blind","fixed","first"):
        comparison = record["decisions"][name]["comparison"]
        other = rivals[name]
        check = decisions(t,comparison,other["final"],final["final"]) if comparison else None
        direct[name] = {k:credit(final["graphs"][k],other["graphs"][k],
                        check["shapes"][k]["status"] if check else None) for k in t.dims}
    for k,dims in t.dims.items():
        row = dict(task=t.task,shape=k,dims="x".join(map(str,dims)),g0=t.g0,seed=t.seed,
                   inherited=t.start[k],seed_graph_original=t.graphs[k]==t.seed_graphs[k])
        for name,arm in arms.items():
            data = arm["shapes"][k]
            seed = arm["attempts"][-1]["vs_seed"]
            values = dict(candidate=arm["final"],action=arm["selected"][k],torch_min=min(data["pytorch"]),
                          torch_iqr=max(data["pytorch_relative_iqr"]),torch_pass=data["pt_pass"],
                          g0_min=min(data["g0"]),g0_status="original" if data["original"] else data["status"],
                          new=data["new"],seed_min=min(seed["decision"]["shapes"][k]["speedups"])
                          if data["new"] else None)
            row.update({name+"_"+field:v for field,v in values.items()})
        for name in direct:
            row["vs_"+name] = direct[name][k]
        yield row


def completed(root):
    """Accept a fresh control run only if earlier runs never reached search."""
    for protocol in sorted(root.glob("*/protocol.json")):
        start=protocol.parent
        options=[start]+sorted(p.parent for p in root.glob(f"control-*/{start.name}/protocol.json"))
        for folder in options:
            if read(folder/"protocol.json")!=read(protocol):
                raise ValueError("recalibration protocol changed")
            if (folder/"ablation.json").is_file():
                yield folder
                break
            if any(folder.rglob("turn.json")) or any(folder.rglob("request-state.json")):
                raise ValueError("cannot replace dispatched trials")
        else:
            raise ValueError("incomplete task: "+start.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("csv",type=Path)
    args=cli.parse_args()
    paths = list(completed(args.root.resolve()))
    if len(paths)!=10:
        raise ValueError("requires all ten tasks")
    data=[row for path in paths for row in rows(path)]
    if len(data)!=100 or len({(r["task"],r["shape"]) for r in data})!=100:
        raise ValueError("incomplete shape set")
    with args.csv.open("x",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
