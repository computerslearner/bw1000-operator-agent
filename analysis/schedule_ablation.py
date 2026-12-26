"""Replay both arms and compare their emitted programs directly on the same BW1000."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from agent.backend import comparison_summary
from agent.generation import read
from agent.schedule_policy import available, validate
from agent.schedule_search import Trial
from agent.source_scoring import bound, pair, receipt
from agent.v2_suite import admitted, final_rows, screen
from optimization.jobs import device_slot
from optimization.shape_program import actions
from runner.process import save

LABELS = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")


def replay(runs, trial, a, b):
    for run, label in zip(runs, LABELS):
        report = read(bound(run["report"]))
        other = a if label.startswith("control") else b
        if (run["label"] != label or report["device"] != trial.base["device"]
                or report["inputs"] != trial.base["inputs"]
                or report["launch_binding"] != trial.base["launch_binding"]
                or report["cpu_affinity"] != [16]
                or [r["source_candidate_id"] for r in report["input_reports"]] != [a, other]
                or comparison_summary(report) != run["summary"]):
            raise ValueError("pair changed")
    return screen(runs, list(trial.dims))


def arm_record(trial, arm):
    folder = trial.out/arm
    record = read(folder/"result.json")
    if (record["plan"] != trial.plan or record["g0"] != trial.g0 or record["arm"] != arm
            or record["task"] != trial.task or len(record["history"]) != 3
            or record["formal_performance_eligible"]):
        raise ValueError("arm identity or budget")
    for i, turn in enumerate(record["history"]):
        previous = record["history"][:i]
        menu = available(trial.task, trial.dims, previous)
        validate(turn["routes"], menu)
        if read(folder/f"turn-{i+1}"/"turn.json") != turn:
            raise ValueError("search trace changed")
        if arm == "model":
            decision = read(bound(turn["model"]))
            request = read(bound(decision["request"]))
            response = read(bound(decision["response"]))
            if (decision["decision"]["routes"] != turn["routes"]
                    or json.loads(response["choices"][0]["message"]["content"]) != decision["decision"]
                    or json.loads(request["messages"][1]["content"])["available"] != menu):
                raise ValueError("model attribution changed")
        else:
            for k, name in turn["routes"].items():
                if name != list(actions(trial.task, trial.dims[k]))[i]:
                    raise ValueError("fixed schedule order changed")
        if read(bound(turn["evaluation"]))["source_candidate_id"] != turn["candidate"]:
            raise ValueError("trial candidate changed")
        if "trial" in turn:
            measured = read(bound(turn["trial"]["report"]))
            if comparison_summary(measured) != turn["trial"]["summary"]:
                raise ValueError("screen changed")
    checks = [read(bound(ref)) for ref in record["evaluations"]]
    for data in checks:
        if (data["status"] != "provisional_pass" or data["source_candidate_id"] != record["final"]
                or any(data[k] != trial.base[k] for k in ("inputs", "device", "launch_binding",
                    "task_hash", "timing_protocol_id", "plan", "scoring_image", "scorer_memory"))):
            raise ValueError("unbound final evaluation")
    result = replay(record["runs"], trial, trial.g0, record["final"])
    shapes = final_rows(checks, list(trial.dims), result["decision"])
    for key, row in shapes.items():
        row["action"] = record["selected"].get(key)
        if row["action"] is None:
            row.update(meets_both=False, status="retained_g0")
    if shapes != record["shapes"] or result != record["decision"]:
        raise ValueError("qualification changed")
    return record


def compare(trial):
    """The fixed program is A. Identical graphs carry zero model credit."""
    out = trial.out/"direct"
    out.mkdir(exist_ok=True)
    if (out/"result.json").exists():
        raise ValueError("already compared")
    fixed, model = [arm_record(trial, arm) for arm in ("fixed", "model")]
    different = [k for k in trial.dims if fixed["graphs"][k] != model["graphs"][k]]
    runs = []
    if different:
        for arm in (fixed, model):
            trial.state["candidates"][arm["final"]] = dict(evaluation=arm["evaluations"][0])
        for label in LABELS:
            child = fixed["final"] if label.startswith("control") else model["final"]
            with admitted(trial.out, trial.pci), device_slot(wait_seconds=60) as slot:
                ref, summary = pair(trial.state, out, label, fixed["final"], child, slot)
            runs.append(dict(label=label, report=ref, summary=summary))
        replay(runs, trial, fixed["final"], model["final"])
    save(out/"result.json", dict(fixed=receipt(trial.out/"fixed/result.json"),
            model=receipt(trial.out/"model/result.json"), runs=runs, different=different,
            formal_performance_eligible=False))


def recheck(trial):
    """One new set of windows per noisy arm, independent of the sign of the estimate."""
    for arm in ("model", "fixed"):
        record = arm_record(trial, arm)
        noisy_pt = [k for k, row in record["shapes"].items() if max(row["pytorch_relative_iqr"]) > .10]
        noisy_g0 = [k for k, row in record["decision"]["decision"]["shapes"].items()
                    if row["status"] == "unstable"]
        if not noisy_pt and not noisy_g0:
            continue
        folder = trial.out/arm/"recheck"
        folder.mkdir(exist_ok=True)
        if (folder/"result.json").exists():
            raise ValueError("one follow-up only")
        cid = record["final"]
        refs, checks = [], []
        for i in range(3):
            ref, data, graphs = trial.measure(folder, "repeat-"+str(i+1), cid)
            if data["status"] != "provisional_pass" or graphs != record["graphs"]:
                raise ValueError("changed final graph or correctness")
            refs.append(ref)
            checks.append(data)
        runs = [trial.paired(folder, label, trial.g0 if label.startswith("control") else cid)
                for label in LABELS]
        decision = replay(runs, trial, trial.g0, cid)
        shapes = final_rows(checks, list(trial.dims), decision["decision"])
        for k, row in shapes.items():
            if k not in record["selected"]:
                row.update(status="retained_g0", meets_both=False)
        save(folder/"result.json", dict(primary=receipt(folder.parent/"result.json"),
             noisy_pt=noisy_pt, noisy_g0=noisy_g0, evaluations=refs, runs=runs,
             decision=decision, shapes=shapes, formal_performance_eligible=False))


def metrics(row):
    pt = min(row["pytorch"])
    return dict(status=row["status"], action=row["action"] or "G0",
                min_g0=min(row["g0"]), median_g0=median(row["g0"]), min_pytorch=pt,
                max_pt_iqr=max(row["pytorch_relative_iqr"]),
                pt_pass=pt >= 1.5 and max(row["pytorch_relative_iqr"]) <= .1,
                both=row["meets_both"])


def rows(trial):
    direct = read(trial.out/"direct/result.json")
    arms = {}
    for arm in ("fixed", "model"):
        if receipt(trial.out/arm/"result.json") != direct[arm]:
            raise ValueError("direct arm changed")
        arms[arm] = arm_record(trial, arm)
    a, b = arms["fixed"], arms["model"]
    diff = [k for k in trial.dims if a["graphs"][k] != b["graphs"][k]]
    if diff != direct["different"] or bool(diff) != bool(direct["runs"]):
        raise ValueError("inconsistent graph comparison")
    if diff:
        decision = replay(direct["runs"], trial, a["final"], b["final"])["decision"]
    for k, shape in trial.dims.items():
        row = dict(task=trial.task, shape=k, dimensions="x".join(map(str, shape)), g0=trial.g0)
        for name, arm in arms.items():
            for field, value in metrics(arm["shapes"][k]).items():
                row[name+"_"+field] = value
            row[name+"_module_accepted"] = arm["deploy"] != trial.g0
            row[name+"_candidate"] = arm["final"]
        if k in diff:
            pair_row = decision["shapes"][k]
            row.update(direct=pair_row["status"], model_over_fixed_min=min(pair_row["speedups"]),
                       model_over_fixed_median=median(pair_row["speedups"]))
        else:
            row.update(direct="same_graph", model_over_fixed_min=None, model_over_fixed_median=None)
        yield row


def export(root, output):
    data = [row for task in read(root/"plan.json")["starts"] for row in rows(Trial(root, task))]
    if len(data) != 100:
        raise ValueError("incomplete suite")
    with output.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("compare", "export", "audit", "recheck"))
    parser.add_argument("task_or_output")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "export":
        export(root, Path(args.task_or_output))
    elif args.action == "recheck":
        recheck(Trial(root, args.task_or_output))
    elif args.action == "audit":
        for row in rows(Trial(root, args.task_or_output)):
            print(row["shape"], row["direct"])
    else:
        compare(Trial(root, args.task_or_output))
