"""Recompute development-only ReduceSum decisions from bound BW1000 summaries."""
from pathlib import Path

from scripts.audit_qwen_deep import check_full, check_pair, verify_scope
from scripts.confirm_qwen_stability import HOLDOUT
from scripts.long_reduce import BASE, FAMILIES, PACKED, TASK, TAIL
from scripts.long_reduce_bandwidth import FAMILY as BANDWIDTH, OPTIONS as REPAIRS
from scripts.long_reduce_layout import LAYOUTS, LONG, MANY
from scripts.long_reduce_load_schedule import OPTIONS as LOAD_SCHEDULES
from scripts.run_qwen_families import pick
from scripts.run_qwen_stability import MODEL, ROOT, SPEC, check_scan, digest, read, require, save
from scripts.summarize_qwen_stability import binding

ARCHIVE = ROOT/"流程/实施证据/hip_forge_qwen_long_reduce"


def audit(folder):
    leaves, evaluations = set(), set()
    a, b, c, d = runs = tuple(folder / label for label in ("long", "layouts", "bandwidth", "load_schedule"))
    for run in runs:
        binding(run)
    p = read(a/"plan.json")
    require(p["policy"] == read(folder/"choice.json") and p["policy"]["model"] == MODEL
            and p["control"] == PACKED and p["prior"] == BASE, "unbound strategy or parent")
    stored = {run.name: read(run/"readout.json") for run in runs}
    results = {}
    for run in runs:
        records = stored[run.name]
        plan = read(run/"plan.json")
        require(plan["control"] == PACKED and plan["formal_performance_eligible"] is False,
                "unbound protocol")
        drivers = {"long": "long_reduce.py", "layouts": "long_reduce_layout.py",
                   "bandwidth": "long_reduce_bandwidth.py",
                   "load_schedule": "long_reduce_load_schedule.py"}
        require(plan["driver"] == digest(ROOT / "scripts" / drivers[run.name]), "source drift")
        groups = plan.get("groups", plan.get("families"))
        modes = plan.get("order", plan.get("options"))
        result = {}
        if run != a:
            reference = read(run/"reference.json")
            require(reference["id"] == PACKED, "layout control drift")
            check_full(run, "parent", SPEC, TASK, reference, records, evaluations)
        for mode in modes:
            v = run/mode
            if run == a:
                gates = read(v/"gates.json")
                require(set(gates) == set(FAMILIES), "trial budget drift")
                scope = {k: groups[k] for k in gates if gates[k]["passed"]}
            elif run == b:
                require(mode in (*LAYOUTS, "late_tall"), "unexpected layout")
                group = MANY if mode == "late_tall" else LONG
                scope = {group: groups[group]} if read(v/"gate.json")["passed"] else {}
            else:
                require(mode in (REPAIRS if run == c else LOAD_SCHEDULES), "unexpected trial")
                scope = {BANDWIDTH: groups[BANDWIDTH]} if read(v/"gate.json")["passed"] else {}
            if not scope:
                require(not (v/"main.json").exists(), "timed invalid candidate")
                continue
            main = read(v/"main.json")
            if run == a:
                require(main["parent"]["id"] == PACKED, "trial control drift")
                check_full(run, mode+"/parent", SPEC, TASK, main["parent"], records, evaluations)
                ref, mix = main["parent"], main["mixed"]
            else:
                ref, mix = reference, main
            verify_scope(ref, mix, scope)
            check_full(run, mode+"/mixed", SPEC, TASK, mix, records, evaluations)
            result[mode] = check_pair(v, scope, leaves)
        if run == a:
            selection = read(a/"selection.json")
            primary = p["policy"]["choice"]
            qualified = pick({primary: result[primary]} if primary in result else {}, groups)
            require(selection == {k: qualified.get(k, "packed") for k in groups if k != TAIL},
                    "policy selection mismatch")
        else:
            selection = pick(result, groups)
            require(selection == read(run/"selection.json"), "layout selection drift")
        confirm = None
        if selection:
            v = run/"confirmation"
            scope = {k: groups[k] for k in selection}
            merged = read(v/"main.json")
            require(merged["parent"]["id"] == (BASE if run == a else PACKED), "confirmation baseline")
            verify_scope(merged["parent"], merged["mixed"], scope)
            measured = {}
            for k, spec, file in (("", SPEC, "main"), ("holdout-", HOLDOUT, "holdout")):
                measured[file] = {side: check_full(run, "confirmation/"+k+side, spec, TASK,
                    val, records, evaluations) for side, val in read(v/(file+".json")).items()}
            verdict = check_pair(v, scope, leaves)
            require(read(run/"result.json")["all_changed_confirmed"] == verdict["whole_task_eligible"],
                    "confirmation drift")
            confirm = {"measurements": measured, "verdict": verdict}
        require(not records, "orphaned measurements")
        results[run.name] = {"trials": result, "selection": selection, "confirmation": confirm}
    return {"schema": "long-reduce-audit-v1", "model_choice": p["policy"],
            "paired_reports": len(leaves), "full_evaluations": len(evaluations),
            "results": results, "formal_performance_eligible": False}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    result = audit(ARCHIVE)
    if parser.parse_args().create:
        save(ARCHIVE/"summary.json", result)
    require(read(ARCHIVE/"summary.json") == result, "summary drift")
    check_scan(ARCHIVE)
    print(result["paired_reports"], "paired reports and", result["full_evaluations"], "full evaluations")
