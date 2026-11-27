"""Bounded orchestration of registered, reviewed HCU candidates."""
import argparse
import copy
import hashlib
import json
import math
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.contract import ROOT, TASK_ID, hash_files, positive_integer
from runner.evaluate import evaluate_candidate, validate_candidate


def validate_config(config):
    config = copy.deepcopy(config)
    if (config.get("schema_version"), config.get("task_id"), config.get("backend")) != (
            "1.0", TASK_ID, "hcu"):
        raise ValueError("only the existing add_relu_fp32_v1 HCU task is implemented")
    candidates = config.get("candidates")
    if not isinstance(candidates, list) or not candidates or candidates[0].get("id") != "baseline":
        raise ValueError("the first registered candidate must be baseline")
    ids, identities = set(), set()
    for candidate in candidates:
        if set(candidate) != {"id", "source", "plan"}:
            raise ValueError("candidate fields must be id, source and plan")
        name = candidate["id"]
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError("candidate ids must be unique nonempty strings")
        source = validate_candidate(candidate["source"])
        if not source.is_relative_to(ROOT / "kernels/hcu"):
            raise ValueError("the HCU registry requires a source in kernels/hcu")
        candidate["source"] = str(source.relative_to(ROOT))
        plan = candidate["plan"]
        if not isinstance(plan, dict) or set(plan) != {"block", "threads"}:
            raise ValueError("plan must contain exactly block and threads")
        for key in plan:
            positive_integer(plan[key], key)
        if plan["block"] > 65536 or plan["threads"] > 1024:
            raise ValueError("plan exceeds the development runner limits")
        identity = (candidate["source"], plan["block"], plan["threads"])
        if identity in identities:
            raise ValueError("duplicate evaluation configuration")
        ids.add(name)
        identities.add(identity)
    return config


def load_config(path):
    return validate_config(json.loads(Path(path).read_text()))


def latency_metric(report, baseline=None):
    """Only stable, correct results on identical task/environment/shapes can rank."""
    if (report.get("status") != "passed" or
            report.get("compile", {}).get("status") != "passed" or
            report.get("correctness", {}).get("status") != "passed" or
            report.get("timing", {}).get("status") != "passed"):
        return None
    if baseline is not None and any(report.get(key) != baseline.get(key)
                                    for key in ("task_hash", "environment_id")):
        return None
    rows = report["timing"].get("shapes", [])
    if not rows or len({row["N"] for row in rows}) != len(rows):
        return None
    if baseline is not None and sorted(row["N"] for row in rows) != sorted(
            row["N"] for row in baseline["timing"]["shapes"]):
        return None
    values = [row.get("candidate", {}).get("median_us") for row in rows]
    if (not all(row.get("stable") is True for row in rows) or
            any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def run(config, *, max_attempts=1, check_only=False, policy="fixed",
        output_root=None, evaluator=None, choose=None):
    config = validate_config(config)
    positive_integer(max_attempts, "max_attempts")
    if policy not in ("fixed", "live"):
        raise ValueError("policy must be fixed or live")
    evaluator = evaluator or evaluate_candidate
    if policy == "live" and choose is None:
        from agent.model import ModelClient
        choose = ModelClient(config["model"]).choose
    started = time.perf_counter()
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id = now.strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
    directory = Path(output_root or ROOT / "results/agent") / run_id
    directory.mkdir(parents=True)
    path = directory / "trajectory.json"
    data = {"schema_version": "1.0", "run_id": run_id, "created_at": now.isoformat(),
            "task_id": config["task_id"], "backend": "hcu", "policy": policy,
            "check_only": bool(check_only), "max_attempts": max_attempts,
            "configuration": config,
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "agent_hash": hash_files(list((ROOT / "agent").glob("*.py"))),
            "source_hashes": {c["source"]: hashlib.sha256((ROOT / c["source"]).read_bytes()).hexdigest()
                              for c in config["candidates"]},
            "status": "running", "stop_reason": None, "best_candidate_id": None,
            "evaluations": [], "decisions": [], "formal_performance_eligible": False,
            "scope": "development orchestration of reviewed candidates; not a code sandbox",
            "cost": {"evaluation_attempts": 0, "model_calls": 0, "model_tokens": 0,
                     "model_usage_unknown_calls": 0, "model_wall_seconds": 0.0,
                     "evaluation_wall_seconds": 0.0, "compile_seconds": 0.0,
                     "total_wall_seconds": 0.0}}

    def save():
        data["cost"]["total_wall_seconds"] = time.perf_counter() - started
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    save()
    remaining = config["candidates"].copy()
    baseline_report, baseline_metric, best_metric = None, None, None
    while remaining and data["cost"]["evaluation_attempts"] < max_attempts:
        candidate = remaining[0]
        if data["evaluations"] and policy == "live":
            data["cost"]["model_calls"] += 1
            data["cost"]["model_usage_unknown_calls"] += 1
            decision_started = time.perf_counter()
            save()
            try:
                selected, metadata = choose(copy.deepcopy(remaining), copy.deepcopy(data["evaluations"]))
                tokens = metadata.get("total_tokens", 0)
                if type(tokens) is not int or tokens < 0:
                    raise ValueError("invalid model token count")
                data["cost"]["model_tokens"] += tokens
                if metadata.get("usage_reported", "total_tokens" in metadata):
                    data["cost"]["model_usage_unknown_calls"] -= 1
                data["decisions"].append({"candidate_id": selected, "metadata": metadata})
                matches = [c for c in remaining if c["id"] == selected]
                if len(matches) != 1:
                    raise ValueError("model must choose an untested registered candidate")
                candidate = matches[0]
            except Exception as exc:
                data.update(status="decision_failed", stop_reason="invalid_or_failed_model_decision")
                data["decision_error_type"] = type(exc).__name__
                break
            finally:
                data["cost"]["model_wall_seconds"] += time.perf_counter() - decision_started
                save()
        remaining.remove(candidate)
        data["cost"]["evaluation_attempts"] += 1
        evaluation_start = time.perf_counter()
        save()
        try:
            report, report_path = evaluator(candidate["source"], **candidate["plan"],
                                            check_only=check_only)
        except Exception as exc:
            report = {"status": "platform_error", "error_type": type(exc).__name__}
            report_path = None
        elapsed = time.perf_counter() - evaluation_start
        data["cost"]["evaluation_wall_seconds"] += elapsed
        data["cost"]["compile_seconds"] += report.get("compile", {}).get("seconds", 0.0)
        metric = None if check_only else latency_metric(report, baseline_report)
        if baseline_report is None:
            baseline_report, baseline_metric = report, metric
        score = baseline_metric / metric if metric is not None and baseline_metric is not None else None
        row = {"candidate_id": candidate["id"], "plan": candidate["plan"],
               "status": report["status"], "report": str(report_path) if report_path else None,
               "correctness_status": report.get("correctness", {}).get("status", "not_run"),
               "metric_us": metric, "score": score,
               "timing": report.get("timing", {"status": "not_run"}),
               "evaluation_wall_seconds": elapsed}
        data["evaluations"].append(row)
        if metric is not None and (best_metric is None or metric < best_metric):
            best_metric, data["best_candidate_id"] = metric, candidate["id"]
        save()
        if candidate["id"] == "baseline" and (report["status"] != "passed" or
                (not check_only and baseline_metric is None)):
            data.update(status="baseline_failed", stop_reason="baseline_failed_or_unrankable")
            break
    if data["status"] == "running":
        data.update(status="completed", stop_reason=("candidate_space_exhausted" if not remaining
                                                     else "evaluation_budget_exhausted"))
    save()
    return data, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/agent_add_relu_thinking.json"))
    parser.add_argument("--policy", choices=("fixed", "live"), default="fixed")
    parser.add_argument("--max-attempts", type=int, default=1,
                        help="total evaluations including mandatory baseline; failures count")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        data, path = run(load_config(args.config), max_attempts=args.max_attempts,
                         policy=args.policy, check_only=args.check_only)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": data["status"], "trajectory": str(path),
                      "best_candidate_id": data["best_candidate_id"]}, ensure_ascii=False))
    return 0 if data["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
