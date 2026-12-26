"""Run isolated incremental schedule trials without mutating the original suite."""
import argparse
import math
from pathlib import Path

from agent.generation import read
from agent.inherited_policy import choose, resolve
from agent.schedule_search import Trial, geometry
from agent.source_scoring import bound, receipt, pair, noise_gate
from agent.v2_suite import admitted, final_rows
from optimization.device_worker import CACHE
from optimization.inherited_program import build, canonical
from optimization.jobs import device_slot
from optimization.shape_gates import assess_windows
from runner.contract import ROOT
from runner.process import save

ARMS = ("feedback","blind","fixed")
LABELS = ("control-1","control-2","screen","confirm-1","confirm-2")


def prepare(root, prior, task):
    trial = Trial(prior, task)
    base = receipt(trial.out/"fixed/result.json")
    old = read(bound(base))
    if old["g0"] != trial.g0 or old["plan"] != trial.plan or old["task"] != task:
        raise ValueError("seed identity changed")
    folder = root/task
    folder.mkdir(parents=True)
    files = ["agent/inherited_policy.py","optimization/inherited_program.py","agent/inherited_search.py",
             "optimization/inherited_rows.py","optimization/reduce_variants.py","optimization/grid_edit.py"]
    save(folder/"protocol.json",dict(schema="inherit-2",task=task,seed=base,prior=trial.plan,
         code=[receipt(ROOT/file) for file in files], arms=list(ARMS), rounds=3, target="torch > 1.5",
         windows=list(LABELS), max_rebuild=1, formal_performance_eligible=False))


def open_trial(folder):
    spec = read(folder/"protocol.json")
    for ref in spec["code"]:
        bound(ref)
    trial = Trial(bound(spec["prior"]).parent,spec["task"])
    trial.out = folder
    (folder/"admissions").mkdir(exist_ok=True)
    trial.protocol = receipt(folder/"protocol.json")
    old = read(bound(spec["seed"]))
    trial.seed = old["deploy"]
    if trial.seed == trial.g0:
        trial.start = dict.fromkeys(trial.dims, "G0")
        trial.seed_graphs = trial.graphs
    else:
        if trial.seed != old["final"] or not old["decision"]["usable"]:
            raise ValueError("unqualified initial schedule")
        trial.start = {k: canonical(trial.task,old["selected"].get(k,"G0")) for k in trial.dims}
        trial.seed_graphs = old["graphs"]
        trial.state["candidates"][trial.seed] = dict(evaluation=old["evaluations"][0])
    return trial


def checked_pair(t, folder, label, a, b):
    folder.mkdir(parents=True, exist_ok=True)
    with admitted(t.out,t.pci), device_slot(wait_seconds=60) as slot:
        proof, summary = pair(t.state,folder,label,a,b,slot)
    data = read(bound(proof))
    if (data["device"] != t.base["device"] or data["inputs"] != t.base["inputs"]
            or data["cpu_affinity"] != [16] or data["launch_binding"] != t.base["launch_binding"]
            or [r["source_candidate_id"] for r in data["input_reports"]] != [a,b]
            or set(summary["shapes"]) != set(t.dims)):
        raise ValueError("wrong paired inputs")
    return dict(label=label,report=proof,summary=summary)


def controls(t,folder,base):
    return [checked_pair(t,folder,label,base,base) for label in LABELS[:2]]


def confirm(t, folder, base, final, aa=None):
    runs = list(aa or controls(t,folder,base))
    runs += [checked_pair(t,folder,label,base,final) for label in LABELS[2:]]
    return dict(a=base,b=final,runs=runs,decision=assess_windows(runs,t.dims))


def timing(data):
    return {r["shape_id"]:r["wall_speedup"] for r in data["timing"]["shapes"]}


def advance(parent, child, before, after, visited, speeds, stats, threshold, blocks):
    """Record direct current/challenger measurements. Only changed, fresh graphs can win."""
    selected, expected, observed = parent.copy(), before.copy(), {}
    for k in parent:
        if parent[k] == child[k] and before[k] != after[k]:
            raise ValueError("untouched graph changed: "+k)
        row = stats.get(k)
        speed = row["speedup"] if row else None
        if after[k] == before[k]:
            state = "kept" if parent[k] == child[k] else "equivalent"
        elif after[k] in visited[k]:
            state = "duplicate"
        elif not row:
            raise ValueError("missing direct comparison")
        elif (not math.isfinite(speed) or speed<=0 or any(
                not 0<=row[s]["relative_iqr"]<=.1 for s in ("candidate","reference"))):
            state = "noisy"
        elif speed >= 1+threshold:
            state = "promote"
            selected[k],expected[k] = child[k],after[k]
        else:
            state = "loss" if speed <= 1/(1+threshold) else "flat"
        visited[k].add(after[k])
        observed[k] = [round(speeds[k],4),round(speed,4) if speed else None,blocks[k],state]
    return selected,expected,observed


def verify(t, folder, cid, expected, label):
    proof, data, actual = t.measure(folder,label,cid)
    if data["status"] != "provisional_pass" or actual != expected:
        raise ValueError("failed full merged check or graph identity")
    return proof,data


def candidates(t, out, arm, gates):
    parent, graphs, current = t.start, t.seed_graphs, t.seed
    visited = {k:{graphs[k],t.graphs[k]} for k in t.dims}
    history = []
    threshold = max(g["min_gain"] for g in gates)
    initial = {k:round(v,4) for k,v in timing(read(bound(t.state["candidates"][t.seed]["evaluation"]))).items()}
    for i in range(3):
        work = out/f"turn-{i+1}"
        work.mkdir(exist_ok=True)
        edits = choose(t,work,arm,t.start,parent,history,initial)
        child = resolve(t.task,t.dims,parent,edits)
        record = dict(edits=edits,before=parent,after=child,parent=current)
        if (work/"decision.json").exists():
            record["model"] = receipt(work/"decision.json")
        elif (work/"request-state.json").exists():
            record["invalid"] = receipt(work/"request-state.json")
        print(t.task,arm,i+1,edits,flush=True)
        selected,expected = parent,graphs
        if child == parent:
            record.update(observed={"status":"invalid_response" if "invalid" in record else "no_change"})
        else:
            cid = build(t,child)
            record["candidate"] = cid
            try:
                ref, data, actual = t.measure(work,"test",cid)
            except RuntimeError:
                compile_dir = work/"test-1"/("compile-"+cid)
                process = compile_dir/"process.json"
                log = compile_dir/"process.log"
                if not (process.is_file() and log.is_file() and read(process)["returncode"] == 1
                        and b"Traceback" in log.read_bytes()):
                    raise
                record.update(compile_log=receipt(log),observed=dict(status="compile_error"),
                              best=parent,incumbent=current,expected=graphs)
                history.append(record)
                save(work/"turn.json",record)
                continue
            record.update(evaluation=ref,graphs=actual)
            if data["status"] != "provisional_pass":
                record["observed"] = dict(status=data["status"], failed=sorted({
                    r["shape_id"] for r in data["correctness"]["cases"] if r["status"]!="provisional_pass"}))
            else:
                stats = {}
                if any(actual[k] not in visited[k] for k in t.dims):
                    record["direct"] = checked_pair(t,work,"challenge",current,cid)
                    stats = record["direct"]["summary"]["shapes"]
                pkg, = [p for p in CACHE.glob("*/"+cid+".json") if receipt(p)["sha256"]==data["device_packages"][cid]]
                cases = read(pkg)["cases"]
                blocks = {k: math.prod(cases[geometry(v)]["graph"]["calls"][0]["grid"]) for k,v in t.dims.items()}
                selected,expected,record["observed"] = advance(
                    parent,child,graphs,actual,visited,timing(data),stats,threshold,blocks)
                if selected != parent:
                    current = cid if selected == child else build(t,selected)
                    if current != cid:
                        record["merge"],_ = verify(t,work,current,expected,"merge")
        parent,graphs = selected,expected
        record.update(best=parent,incumbent=current,expected=graphs)
        history.append(record)
        save(work/"turn.json",record)
        print("accepted",[k for k in parent if parent[k]!=record["before"][k]],flush=True)
    return history

def pt_pass(row):
    return min(row["pytorch"]) > 1.5 and max(row["pytorch_relative_iqr"]) <= .10


def reject(changed, decision):
    return {k for k in changed if decision["shapes"][k]["status"] != "gain"}


def run(t, arm):
    out = t.out/arm
    out.mkdir(exist_ok=True)
    if (out/"result.json").exists():
        raise ValueError("already completed")
    aa = controls(t,t.out/"seed-controls",t.seed)
    gates = [noise_gate(r["summary"],dict(max_relative_iqr=.1,min_gain_floor=.03)) for r in aa]
    if not all(g["stable"] for g in gates):
        raise ValueError("unstable seed control")
    history = candidates(t,out,arm,gates)
    latest = history[-1]
    selected,expected = latest["best"].copy(),latest["expected"].copy()
    cid = latest["incumbent"]
    attempts = []
    for attempt in range(3):
        folder = out/f"final-{attempt}"
        folder.mkdir(exist_ok=True)
        changed = [k for k in selected if expected[k]!=t.seed_graphs[k]]
        proofs, reports = zip(*(verify(t,folder,cid,expected,"torch-"+str(j)) for j in range(3)))
        if len({p["sha256"] for p in proofs}) != 3:
            raise ValueError("duplicate final measurement")
        match = confirm(t,folder/"vs-seed",t.seed,cid,aa) if changed else None
        failed = reject(changed,match["decision"]) if match else set()
        attempts.append(dict(candidate=cid,changed=changed,rejected=sorted(failed),
                             checks=list(proofs),vs_seed=match))
        if not failed:
            break
        rollback = changed if attempt else failed
        for k in rollback:
            selected[k],expected[k] = t.start[k],t.seed_graphs[k]
        cid = t.seed if expected == t.seed_graphs else build(t,selected)
    else:
        raise ValueError("unverified fallback")
    versus = match if match and t.g0==t.seed else confirm(t,folder/"vs-g0",t.g0,cid)
    rows = final_rows(reports,list(t.dims),versus["decision"])
    for k,row in rows.items():
        row["new"] = k in changed
        row["pt_pass"] = pt_pass(row)
        row["original"] = expected[k] == t.graphs[k]
    save(out/"result.json",dict(arm=arm,task=t.task,protocol=t.protocol,g0=t.g0,seed=t.seed,
         history=history,attempts=attempts,final=cid,graphs=expected,selected=selected,
         versus=versus,shapes=rows,formal_performance_eligible=False))
    print("verified",t.task,arm,changed,"torch",sum(v["pt_pass"] for v in rows.values()),flush=True)


def compare(t):
    records = {}
    for name in ARMS:
        proof = receipt(t.out/name/"result.json")
        result = read(bound(proof))
        if result["protocol"] != t.protocol or result["arm"] != name:
            raise ValueError("arm mismatch")
        records[name] = result
        t.state["candidates"][result["final"]] = dict(evaluation=result["attempts"][-1]["checks"][0])
    final = records["feedback"]
    first = final["history"][0]
    if first["incumbent"] != t.seed:
        t.state["candidates"][first["incumbent"]] = dict(evaluation=first.get("merge",first["evaluation"]))
    records["first"] = dict(final=first["incumbent"],graphs=first["expected"])
    decisions = {}
    for name in ("blind","fixed","first"):
        other = records[name]
        diff = [k for k in t.dims if other["graphs"][k] != final["graphs"][k]]
        runs = confirm(t,t.out/("vs-"+name),other["final"],final["final"]) if diff else None
        decisions[name] = dict(changed=diff,comparison=runs)
    save(t.out/"ablation.json",dict(protocol=t.protocol,arms={a:receipt(t.out/a/"result.json") for a in ARMS},
                                  decisions=decisions,formal_performance_eligible=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("task")
    cli.add_argument("action",choices=["prepare","compare",*ARMS])
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action=="prepare":
        prepare(root,ROOT/"results/paired-schedules",args.task)
    else:
        trial = open_trial(root/args.task)
        with device_slot(trial.out/".lock"):
            if args.action=="compare":
                compare(trial)
            else:
                run(trial,args.action)
