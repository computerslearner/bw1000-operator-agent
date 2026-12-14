"""Paired normal timing from approved weekly evaluations."""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.contract import ROOT, hash_files, report_run_id
from runner.observation import (check_observed_call, evaluation_report, observation_task,
                                saved_inputs, snapshot_source, verify_runtime)


def learning_checked_call(task, kernels, row, inputs, tolerance):
    result = check_observed_call(task, kernels, row, inputs, tolerance)
    if task.key == "softmax_v1" and result["status"] == "provisional_pass":
        from runner.weekly import make_timed_calls
        output = make_timed_calls(task, kernels, row, inputs)[1]()
        deviation = float((output.float().sum(dim=-1) - 1).abs().max())
        nonnegative = bool((output >= 0).all())
        result["row_normalization"] = {"max_abs_sum_error":deviation,
            "limit":1e-3,"nonnegative":nonnegative}
        if deviation > 1e-3 or not nonnegative:
            result.update(status="numeric_fail",reason="row_normalization")
    return result


def validate_pair(baseline, candidate, *, experiment="threads", registry=None):
    for report in (baseline, candidate):
        if (report.get("task_id"), report.get("numeric_profile"), report.get("spec_version"),
                report.get("scope_selection")) != ("OP02", "F32-v1", "weekly-v2.0", "all"):
            raise ValueError("both reports must cover all OP02/F32-v1 weekly shapes")
        checks = report.get("correctness", {})
        cases = checks.get("cases", [])
        coverage = report.get("coverage", [])
        if (report.get("status") != "provisional_pass" or checks.get("status") != "provisional_pass"
                or report.get("compile", {}).get("status") != "passed" or len(cases) != 20
                or len({c["case_id"] for c in cases}) != 20
                or any(c["status"] != "provisional_pass" for c in cases)
                or {c["shape_id"] for c in coverage} != {f"R{i:02}" for i in range(1, 9)}
                or any(c["correctness_status"] != "provisional_pass" for c in coverage)):
            raise ValueError("both configurations must pass the complete correctness gate")
    for key in ("task_hash", "environment_id", "tolerance_record"):
        if not baseline.get(key) or baseline[key] != candidate.get(key):
            raise ValueError("comparison differs in " + key)
    if baseline["device"]["pci_bus_id"] != candidate["device"]["pci_bus_id"]:
        raise ValueError("comparison requires the same physical device")
    if not baseline["inputs"]["cases"] or baseline["inputs"]["cases"] != candidate["inputs"]["cases"]:
        raise ValueError("comparison requires identical saved input records, not merely matching seeds")
    if not baseline.get("source_hash") or not candidate.get("source_hash"):
        raise ValueError("source hashes are required")
    if experiment == "threads":
        if baseline["source_hash"] != candidate["source_hash"]:
            raise ValueError("thread comparison requires the same source")
        if (baseline["plan"], candidate["plan"]) != (
                {"block": 256, "threads": 128}, {"block": 256, "threads": 256}):
            raise ValueError("thread comparison changes only threads 128 to 256")
    elif experiment == "scalar-buffer":
        expected = [ROOT/"kernels/hcu/reduce_sum_fp32.py", ROOT/"kernels/hcu/reduce_sum_fp32_buffer.py"]
        if ([Path(r.get("source_path", "")).resolve() for r in (baseline, candidate)] != expected
                or baseline["plan"] != {"block":256,"threads":256}
                or candidate["plan"] != baseline["plan"]
                or baseline["source_hash"] == candidate["source_hash"]):
            raise ValueError("scalar-buffer comparison requires the registered source pair at block=threads=256")
    elif experiment == "agent-registry":
        if registry is None:
            raise ValueError("a reviewed registry is required")
        for report in (baseline, candidate):
            if not any(Path(report.get("source_path", "")).resolve() == registry.root / item["source"]
                       and report["source_hash"] == item["source_sha256"] and report["plan"] == item["plan"]
                       for item in registry.candidates.values()):
                raise ValueError("source and full plan are not registered")
    else:
        raise ValueError("unknown comparison experiment")


def select_timing_rows(records, shape_id=None):
    rows = sorted((r for r in records.values() if r['pattern'] == 'uniform' and r['seed'] == 2026),
                  key=lambda r: r['shape_id'])
    if len(rows) != 8 or {r['shape_id'] for r in rows} != {f'R{i:02}' for i in range(1,9)}:
        raise ValueError('eight saved timing shapes are required')
    if shape_id is not None:
        rows = [r for r in rows if r['shape_id'] == shape_id]
        if not rows:
            raise ValueError('selected shape is absent from the approved inputs')
    return rows


def compare(baseline_path, candidate_path, *, shape_id=None, experiment="threads", registry=None, run_id=None, learning_reference=None, learning_seed=None):
    import os
    import sys
    import torch
    from runner.compiler import build_shapes
    from runner.device import verify_assigned_device
    from runner.environment import device_snapshot
    from runner.timing import benchmark_weekly_pair
    from runner.weekly import current_toolchain, make_timed_calls
    from runner.process import save

    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    sys.dont_write_bytecode = True
    paths, reports, report_hashes = zip(*(evaluation_report(path) for path in (baseline_path, candidate_path)))
    if experiment == "source-bundle":
        active_binding = json.loads(os.environ.get("HLK_PREPARED_LAUNCH_BINDING", "null"))
        if any(report.get("launch_binding") != active_binding for report in reports):
            raise ValueError("source comparison requires the same bound host launcher")
        if not all(report.get("source_candidate_id") for report in reports):
            raise ValueError("source-bundle comparison requires two registered source candidates")
    else:
        validate_pair(*reports, experiment=experiment, registry=registry)
    task, rows = observation_task(reports[0], full=True)
    other_task, other_rows = observation_task(reports[1], full=True)
    if task.key != other_task.key or any(reports[0][key] != reports[1][key] for key in
            ("task_hash", "environment_id", "tolerance_record", "timing_protocol_id", "inputs")):
        raise ValueError("comparison requires the same task, environment, protocol and saved inputs")
    if reports[0]["device"]["pci_bus_id"] != reports[1]["device"]["pci_bus_id"] or rows != other_rows:
        raise ValueError("comparison requires the same device and input records")
    full_shape_ids = [row["shape_id"] for row in rows]
    if experiment == "scalar-buffer" and shape_id != "R07":
        raise ValueError("the scalar-buffer experiment is scoped to R07")
    if shape_id is not None:
        selected = set(shape_id.split(','))
        rows = [row for row in rows if row["shape_id"] in selected]
        if selected != {row["shape_id"] for row in rows}:
            raise ValueError("selected shape is absent from the approved inputs")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id = report_run_id(run_id, now=now)
    directory = ROOT / "reports/comparisons" / run_id
    directory.mkdir(parents=True)
    result = {"schema_version": {"threads": "op02-thread-comparison-v1", "scalar-buffer": "op02-scalar-buffer-comparison-v1",
                               "agent-registry": "op02-agent-comparison-v1", "source-bundle": "weekly-source-comparison-v1"}[experiment],
              "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "experiment": experiment, "source_hashes": [r["source_hash"] for r in reports], "run_id": run_id,
              "created_at": now.isoformat(), "status": "running", "stage": "provenance",
              "task_id": task.task_id, "task_key": task.key, "numeric_profile": reports[0]["numeric_profile"],
              "spec_version": reports[0]["spec_version"], "timing_protocol_id": reports[0]["timing_protocol_id"],
              "full_shape_ids": full_shape_ids,
              "plans": [r["plan"] for r in reports], "source_hash": reports[0]["source_hash"],
              "task_hash": reports[0]["task_hash"], "environment_id": reports[0]["environment_id"],
              "tolerance_record": reports[0]["tolerance_record"],
              "input_reports": [{"path": str(path), "sha256": checksum,
                                 **{key: report[key] for key in ("source_candidate_id", "source_manifest_sha256") if key in report}}
                                for path, report, checksum in zip(paths, reports, report_hashes)],
              "runner_hash": hash_files(list((ROOT / "runner").glob("*.py"))),
              "implementation_labels": ({"reference": "baseline_threads128", "candidate": "trial_threads256"}
                  if experiment == "threads" else {"reference": "plain_scalar_threads256", "candidate": "buffer_scalar_threads256"}
                  if experiment == "scalar-buffer" else {"reference": "registered_baseline", "candidate": "registered_candidate"}),
              "shape_selection": shape_id or "all",
              "primary_metric": "wall_group_mean_us", "profile": {"status": "not_collected"},
              "formal_performance_eligible": False, "decision": "development_only" if experiment == "source-bundle" else "retain_default128_pending_review",
              "correctness": {"status": "not_run"}, "timing": {"status": "not_run", "shapes": []},
              "device_before": device_snapshot(), "learning_reference": learning_reference, "learning_seed": learning_seed, "learning_inputs": {}}
    output = directory / "report.json"
    started = time.perf_counter()
    save(output, result)
    try:
        result["device"] = verify_assigned_device()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        for report in reports:
            result["runtime"] = verify_runtime(report, result["device"])
        result["toolchain"] = current_toolchain()
        result["inputs"] = reports[0]["inputs"]
        sources = [snapshot_source(path, report, directory / f"source{index}")
                   for index, (path, report) in enumerate(zip(paths, reports))]
        result["stage"] = "compile"
        save(output, result)
        kernels, builds = [], []
        for index, (report, (source, source_root)) in enumerate(zip(reports, sources)):
            label = f"configuration{index}"
            compiled, records = build_shapes(source, [task.shape_key(row) for row in rows],
                                             report["plan"], directory / label, source_root=source_root)
            kernels.append(compiled)
            builds.append({"plan": report["plan"], "source_hash": report["source_hash"], "shapes": records})
        result["compile"] = {"status": "passed", "configurations": builds, "cache_policy": "disabled"}
        result["stage"] = "correctness"
        checks, prepared = [], []
        tolerance = {k: reports[0]["tolerance_record"][k] for k in ("atol", "rtol")}
        with torch.inference_mode():
            for row in rows:
                inputs = saved_inputs(task, row)
                if learning_seed is not None:
                    from runner.weekly import tensor_hash
                    inputs = tuple(v.to("cuda") for v in task.reference.make_inputs({**row, "seed":learning_seed}))
                    result["learning_inputs"][row["shape_id"]] = {
                        "seed":learning_seed, "input_sha256":tensor_hash(*inputs)}
                calls = []
                for index, compiled in enumerate(kernels):
                    checks.append({"shape_id": row["shape_id"], "implementation": "reference" if index == 0 else "candidate",
                                   "threads": reports[index]["plan"]["threads"],
                                   **learning_checked_call(task, compiled, row, inputs, tolerance)})
                    calls.append(make_timed_calls(task, compiled, row, inputs)[1])
                if learning_reference:
                    from runner.weekly import check_regular_call
                    reference = task.reference.reference
                    observed = check_regular_call(task, reference, inputs, **tolerance)
                    checks.append({"shape_id":row["shape_id"], "implementation":"pytorch", **observed})
                    calls[0] = lambda values=inputs: reference(*values)
                    if learning_reference == "pytorch-self":
                        calls[1] = calls[0]
                if experiment == "source-bundle" and task.key in ("reduce_sum_v1", "softmax_v1"):
                    from runner.learning_checks import probes
                    for label, test_inputs in probes(task.key, inputs[0]):
                        for index, compiled in enumerate(kernels):
                            checks.append({"shape_id":row["shape_id"], "implementation":f"source-{index}",
                                "case":label, **learning_checked_call(task, compiled, row, test_inputs, tolerance)})
                prepared.append((row, calls))
            passed = all(c["status"] == "provisional_pass" for c in checks)
            result["correctness"] = {"status": "provisional_pass" if passed else "failed", "cases": checks,
                                     "full_gates": ([len(report["correctness"]["cases"]) for report in reports] if experiment == "source-bundle"
                                                    else "20 cases each in the two approved input reports")}
            save(output, result)
            if not passed:
                result["status"] = "numeric_fail"
            else:
                result["stage"] = "timing"
                save(output, result)
                with (directory / "raw_timing.csv").open("x", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=("shape_id implementation metric round_id sample_id "
                        "inner_repeats elapsed_us group_total_us").split())
                    writer.writeheader()
                    for row, calls in prepared:
                        data = benchmark_weekly_pair(*calls)
                        writer.writerows({"shape_id": row["shape_id"], **s} for s in data["samples"])
                        result["timing"]["shapes"].append({"shape_id": row["shape_id"], "shape": [row[axis] for axis in task.dimensions], **data})
                        save(output, result)
                result["timing"]["status"] = "diagnostic_measured"
                result.update(status="diagnostic_measured", stage="complete")
    except Exception as exc:
        result.update(status="failed", error=repr(exc))
        if result["stage"] == "timing":
            result["timing"]["status"] = "failed"
    finally:
        result["device_after"] = device_snapshot()
        result["cost_seconds"] = time.perf_counter() - started
        save(output, result)
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", required=True)
    parser.add_argument("--candidate-report", required=True)
    parser.add_argument("--shape-id")
    parser.add_argument("--learning-seed", type=int)
    parser.add_argument("--learning-reference", choices=("pytorch", "pytorch-self"))
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--experiment", choices=("threads", "scalar-buffer", "agent-registry", "source-bundle"), default="threads")
    parser.add_argument("--registry", help="reviewed project config; required for agent-registry")
    args = parser.parse_args()
    registry = None
    if args.experiment == "agent-registry":
        from agent.registry import Registry
        config_path = Path(args.registry or "").resolve()
        if not config_path.is_relative_to(ROOT / "configs") or not config_path.is_file():
            parser.error("agent-registry requires a project config in configs/")
        registry = Registry(json.loads(config_path.read_text()), ROOT)
    result, path = compare(args.baseline_report, args.candidate_report, shape_id=args.shape_id,
                           experiment=args.experiment, registry=registry, run_id=args.run_id,
                           learning_reference=args.learning_reference, learning_seed=args.learning_seed)
    print(json.dumps({"status": result["status"], "report": str(path)}))
    return 0 if result["status"] == "diagnostic_measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
