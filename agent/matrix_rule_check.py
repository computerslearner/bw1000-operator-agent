"""Independent aligned MMAC rule arm. Retain the original G0 and agent results."""
import argparse
from pathlib import Path
import time

from agent.generation import read
from agent.source_scoring import bound, pair, receipt, stage
from agent.v2_suite import admitted, final_rows, screen
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from optimization.matrix_mmac import materialize
from optimization.shape_registry import task_shapes
from runner.process import save


def run(folder, out):
    start = read(folder/"start/baseline.json")
    base = read(bound(start["timed"]))
    task, pci = base["task_key"], base["device"]["pci_bus_id"]
    if task != "matmul_v1" or pci != start["pci"] or base["source_candidate_id"] != start["candidate"]:
        raise ValueError("requires a bound MatMul G0")
    original = start["candidate"]
    store = CandidateStore()
    parent = store.load(original)
    rule = materialize(store, parent, task, base["shape_spec"])
    if rule.manifest["parent_id"] != original:
        raise ValueError("rule has a different G0")
    ids = [r["shape_id"] for r in task_shapes(task)]
    out.mkdir()
    (out/"admissions").mkdir()
    state = dict(spec=dict(baseline=start["timed"], cpu_affinity=[16], limits=dict(wall=2400)),
                 started=time.time(), candidates={original:dict(evaluation=start["timed"])})
    save(out/"plan.json", dict(original=original, rule=rule.id, state=state, source=receipt(Path(__file__)),
                              windows=["control-1","control-2","screen","confirm-1","confirm-2"],
                              origin="fixed_rule", formal_performance_eligible=False))
    args = ["--task",task,"--scope","all","--candidate-id",rule.id]
    for key, value in base["plan"].items():
        args.extend(["--"+key,str(value)])
    reports, checks = [], []
    for label in ("check", "eval", "repeat-1", "repeat-2"):
        with admitted(out, pci), device_slot(wait_seconds=60) as slot:
            path, report = stage(state,out,label,"runner.evaluate",
                                 args+(["--check-only"] if label=="check" else []),[rule.id],slot)
        if (report["status"] != "provisional_pass" or report["source_candidate_id"] != rule.id or
                any(base[k] != report[k] for k in ("device","inputs","plan","scoring_image","task_hash",
                                                   "scorer_memory","launch_binding","timing_protocol_id"))
                or len(report["correctness"]["cases"]) != len(base["correctness"]["cases"])):
            raise ValueError("failed rule evaluation: "+str(path))
        checks.append(receipt(path))
        if label != "check":
            reports.append(report)
    state["candidates"][rule.id] = dict(evaluation=checks[1])
    runs = []
    for label in read(out/"plan.json")["windows"]:
        child = original if label.startswith("control") else rule.id
        with admitted(out, pci), device_slot(wait_seconds=60) as slot:
            proof, summary = pair(state,out,label,original,child,slot)
        report = read(bound(proof))
        if (report["inputs"] != base["inputs"] or report["device"] != base["device"]
                or [r["source_candidate_id"] for r in report["input_reports"]] != [original,child]):
            raise ValueError("rule pair binding changed")
        runs.append(dict(label=label, report=proof, summary=summary))
    decision = screen(runs,ids)
    save(out/"result.json",dict(plan=receipt(out/"plan.json"),checks=checks,runs=runs,screen=decision,
                               shapes=final_rows(reports,ids,decision["decision"]), formal_performance_eligible=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_folder", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    run(args.task_folder.resolve(),args.output.resolve())
