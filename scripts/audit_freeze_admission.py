"""Audit portable evidence from the known-shape freeze admission run."""
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, median, quantiles

from scripts.audit_qwen_deep import check_full
from scripts.confirm_qwen_stability import HOLDOUT
from scripts.qwen_portfolios import ARMS, task_list
from scripts.run_qwen_stability import MODEL, ROOT, SPEC, check_scan, digest, read, require, save
from scripts.stage_freeze_admission import BANK_HASH, REDUCE, REDUCE_ID, SCOPES, adjudicate, control_result, sentinels
from scripts.summarize_qwen_stability import binding, leaf_ids

ARCHIVE = ROOT/"流程/实施证据/hip_forge_qwen_freeze_admission"


def audit(folder):
    locked = read(folder/"index.json")
    old = read(ROOT/"流程/实施证据/hip_forge_qwen_deep/bank.json")
    require(digest(ROOT/"流程/实施证据/hip_forge_qwen_deep/bank.json") == BANK_HASH
            and locked["driver_sha256"] == digest(ROOT/"scripts/stage_freeze_admission.py")
            and locked["prior_bank_sha256"] == BANK_HASH and locked["formal_performance_eligible"] is False
            and locked["model"] == MODEL and locked["main_spec"] == digest(ROOT/SPEC)
            and locked["regression_spec"] == digest(ROOT/HOLDOUT), "lock drift")
    measure_ids, control_ids, ledger = set(), set(), {}
    report = {scope: {arm: {} for arm in ARMS} for scope in SCOPES}
    for task in task_list():
        path = folder/task
        binding(path)
        if (path/"resume-device").is_dir():
            binding(path/"resume-device")
        record = read(path/"result.json")
        ledger[task] = record
        for scope, spec in SCOPES.items():
            for arm in ARMS:
                lock = locked["tasks"][task][arm]
                require(locked["tasks"][task]["pilot_trajectory"] == old["tasks"][task]["pilot_trajectory"],
                        "pilot provenance drift")
                if task != REDUCE or arm != "candidate":
                    require(lock == old["tasks"][task][arm], "unexpected source selection")
                else:
                    require(lock["id"] == REDUCE_ID and
                            locked["tasks"][task]["origin"] == "long_reduce_layout_confirmation", "reduce drift")
                run = record["measurements"][scope][arm]
                directory = path/scope/arm
                if run["status"] != "passed":
                    receipt = directory/"eval_receipt.json"
                    require((digest(receipt) if receipt.is_file() else None) == run["receipt_sha256"],
                            "failure receipt drift")
                    continue
                m = read(directory/"metrics.json")
                require(m == run["metrics"], "ledger drift")
                if scope == "main":
                    require(m["id"] == lock["id"], "main package drift")
                require(all(lock["routes"][sid]["source"] == obs["source"] for sid, obs in m["shapes"].items()),
                        "evaluated sources differ from lock")
                result = check_full(path, scope+"/"+arm, spec, task, m,
                                    {scope+"/"+arm: read(directory/"readout.json")}, measure_ids)
                report[scope][arm][task] = result
        if record["controls"]:
            windows = read(path/"controls/windows.json")
            trace = read(path/"controls/samples.json")
            ids = leaf_ids(windows)
            require(not (ids & control_ids) and len(ids) == len(sentinels(task))*2, "reused controls")
            control_ids.update(ids)
            for item in windows:
                leaves = item["report"]["per_shape_sha256"]
                body = json.dumps({"label": item["label"], "receipts": leaves}, sort_keys=True).encode()
                require(set(leaves) == set(sentinels(task)) and
                        hashlib.sha256(body).hexdigest() == item["report"]["sha256"], "control hash drift")
                for sid, x in item["summary"]["shapes"].items():
                    proof = trace[item["label"]][sid]
                    require(proof["report_sha256"] == leaves[sid], "wrong raw sample receipt")
                    for side in ("reference", "candidate"):
                        data = proof[side]
                        wall = data["wall_group_mean_us"]
                        events = data["event_single_us"]
                        require(len(wall) == 15 and len(events) == 150 and
                                all(math.isfinite(v) and v > 0 for v in (*wall, *events)), "bad samples")
                        q1, _, q3 = quantiles(wall, n=4, method="inclusive")
                        require(x[side]["median_us"] == median(wall) and
                                math.isclose(x[side]["relative_iqr"], (q3-q1)/median(wall), rel_tol=1e-8),
                                "wall summary differs from raw groups")
                    require(math.isclose(x["speedup"], x["reference"]["median_us"] /
                                         x["candidate"]["median_us"], rel_tol=1e-6), "control ratio drift")
            require(control_result(windows, sentinels(task)) == record["controls"], "control verdict drift")
    verdict = adjudicate(ledger)
    require(verdict == read(folder/"result.json"), "aggregate receipt drift")
    return {"verdict": verdict, "locked_index_sha256": digest(folder/"index.json"),
            "paired_controls": len(control_ids), "full_evaluations": len(measure_ids), "tasks": report,
            "equal_weight_task_geomean": {s: {a: geometric_mean(x["geomean"] for x in r.values())
                                            if len(r) == 10 else None for a,r in arms.items()}
                                         for s,arms in report.items()}}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    actual = audit(ARCHIVE)
    if parser.parse_args().create:
        save(ARCHIVE/"summary.json", actual)
    require(actual == read(ARCHIVE/"summary.json"), "summary drift")
    check_scan(ARCHIVE)
    print(actual["verdict"])
