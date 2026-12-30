"""Known-shape admission run for two pinned Qwen source portfolios."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.hip_live_runner import LiveBW1000EvaluatorBackend
from scripts.confirm_qwen_stability import HOLDOUT, measure, verify_windows
from scripts.qwen_portfolios import ARMS, copy_from, inspect, rebuild, task_list, verify
from scripts.read_freeze_admission import readout
from scripts.run_qwen_stability import CPU, MODEL, ROOT, SPEC, check_scan, digest, engine_for, read, require, save

BANK_HASH = "ad227e7655f37adf4f0696d71c1f96a5e41ad95a421db5f424f85c42320270cd"
REDUCE = "reduce_sum_v1"
REDUCE_ID = "48be1d0a78cc5d953cca20d56809f0a3c4454ea463fdb715b279f40bdea2b3f4"
SCOPES = {"main": SPEC, "regression": HOLDOUT}
LIMIT = 0.04


def bind_bank(old, latest, output):
    prior = old / "index.json"
    require(digest(prior) == BANK_HASH and verify(old) == 20, "invalid prior bank")
    index = read(prior)
    require(index["tasks"][REDUCE]["candidate"]["id"] != REDUCE_ID, "reduce is already replaced")
    output.mkdir()
    copy_from(CandidateStore(latest / "results/source_candidates"), CandidateStore(), REDUCE, REDUCE_ID)
    for task, pair in index["tasks"].items():
        for arm in ARMS:
            if task == REDUCE and arm == "candidate":
                pair[arm] = inspect(CandidateStore(), task, REDUCE_ID)
                pair["origin"] = "long_reduce_layout_confirmation"
            else:
                copy_from(CandidateStore(old / "sources"), CandidateStore(), task, pair[arm]["id"])
                require(inspect(CandidateStore(), task, pair[arm]["id"]) == pair[arm],
                        "byte or route drift during import")
    index["prior_bank_sha256"] = BANK_HASH
    index["driver_sha256"] = digest(Path(__file__))
    index["protocol"] = "known-shape-admission-v1"
    save(output / "index.json", index)
    check_scan(output)
    return index


def sentinels(task):
    return ("L02", "L03", "L04") if task == REDUCE else ("L04",)


def controls(engine, report, task, directory):
    windows = []
    directory.mkdir()
    for i in range(1, 3):
        label = f"control-{i}"
        shapes, receipts = {}, {}
        for sid in sentinels(task):
            evaluator = engine.evaluator
            path, summary = evaluator._run_one_compare(report, report, sid, directory / "pairs" / label)
            receipts[sid] = digest(path)
            shapes[sid] = summary["shapes"][sid]
        packed = json.dumps({"label": label, "receipts": receipts}, sort_keys=True).encode()
        windows.append({"label": label, "report": {"sha256": hashlib.sha256(packed).hexdigest(),
                        "per_shape_sha256": receipts}, "summary": {"shapes": shapes}})
    cid = read(report)["source_candidate_id"]
    require(verify_windows(directory, windows, task, cid, cid) == 2 * len(sentinels(task)),
            "control coverage")
    save(directory / "windows.json", windows)
    return windows


def control_result(windows, ids):
    require([w["label"] for w in windows] == ["control-1", "control-2"]
            and all(set(w["summary"]["shapes"]) == set(ids) for w in windows), "control scope")
    rows = {}
    for sid in ids:
        samples = [w["summary"]["shapes"][sid] for w in windows]
        ratios = [x["speedup"] for x in samples]
        drift = max(max(r, 1 / r) - 1 for r in ratios)
        iqr = max(x[k]["relative_iqr"] for x in samples for k in ("reference", "candidate"))
        rows[sid] = {"drift": drift, "maximum_relative_iqr": iqr, "passes": max(drift, iqr) <= LIMIT}
    return rows


def adjudicate(ledger):
    require(set(ledger) == set(task_list()), "ten tasks required")
    stats = {k: {"planned": 10 * (10 if k == "main" else 2),
                 "measured": 0, "ge_1_5": 0, "below_1": []} for k in SCOPES}
    failures, unstable = [], []
    for task, record in ledger.items():
        for scope in SCOPES:
            for arm in ARMS:
                run = record["measurements"][scope][arm]
                if run["status"] != "passed":
                    failures.append([task, scope, arm])
                    continue
                if arm == "candidate":
                    s = stats[scope]
                    for sid, row in run["metrics"]["shapes"].items():
                        speed = row["vs_pytorch"]
                        s["measured"] += 1
                        s["ge_1_5"] += speed >= 1.5
                        if speed < 1:
                            s["below_1"].append([task, sid, speed])
        expected = set(sentinels(task))
        require(set(record["controls"]) in (set(), expected), "unexpected control coverage")
        for sid in sentinels(task):
            if not record["controls"].get(sid, {}).get("passes", False):
                unstable.append([task, sid])
    screening = not failures and stats["main"]["ge_1_5"] >= 95 and all(
        r["planned"] == r["measured"] and not r["below_1"] for r in stats.values())
    return {"candidate": stats, "failed_evaluations": failures, "unstable_or_missing_controls": unstable,
            "screening_pass": screening, "full_known_confirmation_ready": screening and not unstable,
            "formal_performance_eligible": False, "model_requests": 0}


def evaluate_one(engine, portfolio, spec, directory):
    metrics = directory / "metrics.json"
    evidence = directory / "readout.json"
    if metrics.is_file():
        observed = read(metrics)
        if not evidence.is_file():
            save(evidence, readout(directory / "eval_receipt.json", spec))
        require(read(evidence)["report_sha256"] == observed["report_sha256"], "resume receipt drift")
        return {"status": "passed", "metrics": observed}
    require(not directory.exists(), "cannot overwrite a partial evaluation")
    try:
        observed = measure(engine, portfolio, spec, directory)
    except ValueError as exc:
        if str(exc) != "full evaluation failed":
            raise
        failure = directory / "eval_receipt.json"
        return {"status": "failed", "receipt_sha256": digest(failure) if failure.is_file() else None}
    save(directory / "metrics.json", observed)
    save(evidence, readout(directory / "eval_receipt.json", spec))
    return {"status": "passed", "metrics": observed}


def run(out):
    fixed = read(ROOT.parent / "locked/index.json")
    require(fixed["main_spec"] == digest(ROOT / SPEC) and fixed["regression_spec"] == digest(ROOT / HOLDOUT)
            and fixed["driver_sha256"] == digest(Path(__file__)) and fixed["model"] == MODEL, "source lock drift")
    ledger = {}
    for i, task in enumerate(task_list()):
        directory = out / task
        directory.mkdir(exist_ok=True)
        if (directory / "result.json").is_file():
            ledger[task] = read(directory / "result.json")
            continue
        admission = directory
        if (directory / "environment.json").is_file():
            admission = directory / "resume-device"
            admission.mkdir()
        engine, _ = engine_for(task, admission)
        ports = {arm: rebuild(CandidateStore(), task, fixed["tasks"][task][arm]["id"])[0] for arm in ARMS}
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        runs = {}
        print("begin", task, flush=True)
        for scope, spec in SCOPES.items():
            runs[scope] = {}
            for arm in order:
                run = evaluate_one(engine, ports[arm], spec, directory / scope / arm)
                runs[scope][arm] = run
                if scope == "main" and run["status"] == "passed":
                    require(run["metrics"]["id"] == fixed["tasks"][task][arm]["id"], "candidate drift")
                print(task, scope, arm, run["status"], flush=True)
        if runs["main"]["pilot"]["status"] == "passed":
            p = read(directory / "main/pilot/eval_receipt.json")
            w = controls(engine, Path(p["report_path"]), task, directory / "controls")
            stability = control_result(w, sentinels(task))
        else:
            stability = {}
        ledger[task] = {"measurements": runs, "controls": stability}
        save(directory / "result.json", ledger[task])
        check_scan(directory)
    save(out / "result.json", adjudicate(ledger))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "run"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = ROOT.parent
    if args.stage == "lock":
        bind_bank(base.parent / "deep/bank", base.parent / "long_reduce/repo", base / "locked")
    else:
        out = base / "runs/known"
        if args.resume:
            require(out.is_dir() and not (out/"result.json").exists(), "no unfinished run")
        else:
            out.mkdir()
        try:
            run(out)
        finally:
            check_scan(out)
