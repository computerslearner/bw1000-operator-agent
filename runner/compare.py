"""Controlled OP02 comparisons with approved reports and the shared timing protocol."""
import argparse
import csv
import hashlib
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.contract import ROOT, hash_files


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def compare(baseline_path, candidate_path, *, shape_id=None, experiment="threads", registry=None):
    import os
    from importlib.metadata import version
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    import torch
    from runner.compiler import build_shapes
    from runner.device import verify_assigned_device
    from runner.environment import device_snapshot
    from runner.timing import benchmark_weekly_pair
    from runner.weekly import check_call, current_toolchain, make_timed_calls, tensor_hash
    from runner.weekly_op02 import TASK
    from runner.worker import save

    paths = [Path(p).resolve() for p in (baseline_path, candidate_path)]
    if any(not p.is_relative_to(ROOT / "reports/evaluations") for p in paths):
        raise ValueError("input reports must be inside reports/evaluations")
    reports = [json.loads(p.read_text()) for p in paths]
    validate_pair(*reports, experiment=experiment, registry=registry)
    if experiment == "scalar-buffer" and shape_id != "R07":
        raise ValueError("the scalar-buffer experiment is scoped to R07")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id = now.strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
    directory = ROOT / "reports/comparisons" / run_id
    directory.mkdir(parents=True)
    result = {"schema_version": {"threads": "op02-thread-comparison-v1", "scalar-buffer": "op02-scalar-buffer-comparison-v1",
                               "agent-registry": "op02-agent-comparison-v1"}[experiment],
              "experiment": experiment, "source_hashes": [r["source_hash"] for r in reports], "run_id": run_id,
              "created_at": now.isoformat(), "status": "running", "stage": "provenance",
              "task_id": "OP02", "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
              "plans": [r["plan"] for r in reports], "source_hash": reports[0]["source_hash"],
              "task_hash": reports[0]["task_hash"], "environment_id": reports[0]["environment_id"],
              "tolerance_record": reports[0]["tolerance_record"],
              "input_reports": [{"path": str(p), "sha256": digest(p)} for p in paths],
              "runner_hash": hash_files(list((ROOT / "runner").glob("*.py"))),
              "implementation_labels": ({"reference": "baseline_threads128", "candidate": "trial_threads256"}
                  if experiment == "threads" else {"reference": "plain_scalar_threads256", "candidate": "buffer_scalar_threads256"}
                  if experiment == "scalar-buffer" else {"reference": "registered_baseline", "candidate": "registered_candidate"}),
              "shape_selection": shape_id or "all",
              "primary_metric": "wall_group_mean_us", "profile": {"status": "not_collected"},
              "formal_performance_eligible": False, "decision": "retain_default128_pending_review",
              "correctness": {"status": "not_run"}, "timing": {"status": "not_run", "shapes": []},
              "device_before": device_snapshot()}
    output = directory / "report.json"
    started = time.perf_counter()
    save(output, result)
    try:
        result["device"] = verify_assigned_device()
        if result["device"]["pci_bus_id"] != reports[0]["device"]["pci_bus_id"]:
            raise ValueError("assigned device differs from the approved reports")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if hash_files([p for p in TASK.directory.iterdir() if p.is_file()]) != reports[0]["task_hash"]:
            raise ValueError("task/reference/tolerance changed")
        if hash_files([ROOT / "env/environment.json", ROOT / "env/packages.txt", ROOT / "env/activate.sh"]) != reports[0]["environment_id"]:
            raise ValueError("recorded environment changed")
        result["runtime"] = {"torch": version("torch"), "tilelang": version("tilelang"), "hip": torch.version.hip}
        if any(result["runtime"][key] != reports[0]["runtime"][key] for key in ("torch", "tilelang")):
            raise ValueError("installed frameworks changed since the correctness gate")
        result["toolchain"] = current_toolchain()
        result["inputs"] = reports[0]["inputs"]
        for record in result["inputs"]["cases"].values():
            file = Path(record["file"]).resolve()
            if not file.is_relative_to(ROOT / "results/inputs") or digest(file) != record["file_sha256"]:
                raise ValueError("saved input file changed")
        for path, report in zip(paths, reports):
            if digest(path.parent / "candidate.py") != report["source_hash"]:
                raise ValueError("approved candidate snapshot changed")
        source = directory / "candidate.py"
        source.write_bytes((paths[1].parent / "candidate.py").read_bytes())
        sources = [source, source]
        if reports[0]["source_hash"] != reports[1]["source_hash"]:
            sources[0] = directory / "baseline.py"
            sources[0].write_bytes((paths[0].parent / "candidate.py").read_bytes())
        rows = select_timing_rows(result["inputs"]["cases"], shape_id)
        result["stage"] = "compile"
        save(output, result)
        kernels, builds = [], []
        for index, (report, source) in enumerate(zip(reports, sources)):
            label = f"configuration{index}"
            compiled, records = build_shapes(source, [(r["M"], r["N"]) for r in rows],
                                             report["plan"], directory / label)
            kernels.append(compiled)
            builds.append({"plan": report["plan"], "source_hash": report["source_hash"], "shapes": records})
        result["compile"] = {"status": "passed", "configurations": builds, "cache_policy": "disabled"}
        result["stage"] = "correctness"
        checks, prepared = [], []
        tolerance = {k: reports[0]["tolerance_record"][k] for k in ("atol", "rtol")}
        with torch.inference_mode():
            for row in rows:
                x = torch.load(row["file"], map_location="cpu", weights_only=True)["x"]
                if tensor_hash(x) != row["input_sha256"]:
                    raise ValueError("saved tensor values changed")
                inputs = (x.to("cuda"),)
                calls = []
                for index, compiled in enumerate(kernels):
                    kernel = compiled[(row["M"], row["N"])]
                    def checked(value, kernel=kernel):
                        out = torch.full((value.shape[0], 1), float("nan"), dtype=torch.float32, device=value.device)
                        kernel(value, out)
                        return out
                    checks.append({"shape_id": row["shape_id"], "implementation": "reference" if index == 0 else "candidate",
                                   "threads": reports[index]["plan"]["threads"],
                                   **check_call(TASK, checked, inputs, **tolerance)})
                    calls.append(make_timed_calls(TASK, compiled, row, inputs)[1])
                prepared.append((row, calls))
            passed = all(c["status"] == "provisional_pass" for c in checks)
            result["correctness"] = {"status": "provisional_pass" if passed else "failed", "cases": checks,
                                     "full_gates": "20 cases each in the two approved input reports"}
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
                        result["timing"]["shapes"].append({"shape_id": row["shape_id"], "shape": [row["M"], row["N"]], **data})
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
    parser.add_argument("--shape-id", choices=tuple(f"R{i:02}" for i in range(1,9)))
    parser.add_argument("--experiment", choices=("threads", "scalar-buffer", "agent-registry"), default="threads")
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
                           experiment=args.experiment, registry=registry)
    print(json.dumps({"status": result["status"], "report": str(path)}))
    return 0 if result["status"] == "diagnostic_measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
