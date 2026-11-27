"""Subprocess worker for reviewed development candidates; no model credentials."""
import hashlib
import json
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
from runner.compiler import build_shapes
from runner.contract import ROOT, TASK_DIR, hash_files, load_task
from runner.correctness import run_cases
from runner.device import verify_assigned_device
from runner.timing import benchmark_pair
from tasks.add_relu_fp32_v1.reference import make_inputs, reference


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(request_path):
    from runner.contract import TASK_ID
    from runner.task_registry import get_task_adapter
    request_path = Path(request_path).resolve()
    if not request_path.is_relative_to(ROOT / "reports/evaluations"):
        raise ValueError("worker request must be inside the project report directory")
    request = json.loads(request_path.read_text())
    adapter = get_task_adapter(request.get("task_key", TASK_ID))
    return adapter.run_request(request_path)


def run_legacy(request_path):
    request_path = Path(request_path).resolve()
    if not request_path.is_relative_to(ROOT / "reports/evaluations"):
        raise ValueError("worker request must be inside the project report directory")
    directory = request_path.parent
    request = json.loads(request_path.read_text())
    result_path = directory / "worker_result.json"
    result = {"status": "running", "stage": "device", "compile": {"status": "not_run"},
              "correctness": {"status": "not_run"}, "timing": {"status": "not_run"}}
    save(result_path, result)
    try:
        result["device"] = verify_assigned_device()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        rows, policy = load_task()
        if hash_files([ROOT / "env/environment.json", ROOT / "env/packages.txt", ROOT / "env/activate.sh"]) != request["environment_id"]:
            raise RuntimeError("environment changed after submission")
        if hash_files([p for p in TASK_DIR.iterdir() if p.is_file()]) != request["task_hash"]:
            raise ValueError("task changed after submission")
        source = Path(request["source"]).resolve()
        if source.parent != directory or hashlib.sha256(source.read_bytes()).hexdigest() != request["source_hash"]:
            raise ValueError("candidate snapshot changed")
        result["runtime"] = {name: version(name) for name in ("torch", "tilelang", "apache-tvm-ffi")}
        recorded = json.loads((ROOT / "env/environment.json").read_text())
        if (result["runtime"]["torch"] != recorded["torch"]["distribution_version"]
                or result["runtime"]["tilelang"] != recorded["tilelang"]["version"]):
            raise RuntimeError("installed framework versions differ from the recorded environment")

        result["stage"] = "compile"
        save(result_path, result)
        started = time.perf_counter()
        kernels, builds = build_shapes(source, [r["N"] for r in rows],
                                       request["plan"], directory / "generated")
        result["compile"] = {"status": "passed", "seconds": time.perf_counter() - started,
                             "shapes": builds, "cache_policy": "disabled", "cache_hit": False}
        result["stage"] = "correctness"
        save(result_path, result)
        started = time.perf_counter()
        checks = run_cases(kernels, rows, policy)
        all_correct = all(r["status"] == "passed" for r in checks)
        result["correctness"] = {"status": "passed" if all_correct else "failed",
                                 "seconds": time.perf_counter() - started, "cases": checks}
        if not all_correct:
            result.update(status="correctness_failed", stage="correctness")
            save(result_path, result)
            return 2
        if request["check_only"]:
            result["timing"] = {"status": "skipped", "reason": "check_only"}
        else:
            result["stage"] = "timing"
            save(result_path, result)
            started = time.perf_counter()
            measurements = []
            with torch.inference_mode():
                for n in sorted(kernels):
                    a, b = make_inputs(n, 0, device="cuda")
                    def candidate():
                        y = torch.empty_like(a)
                        kernels[n](a, b, y)
                        return y
                    measured = benchmark_pair(lambda: reference(a, b), candidate,
                                              synchronize=torch.cuda.synchronize,
                                              config=policy["timing"])
                    measurements.append({"N": n, **measured})
            stable = all(r["stable"] for r in measurements)
            result["timing"] = {"status": "passed" if stable else "unstable",
                                "seconds": time.perf_counter() - started, "shapes": measurements}
        result.update(status=("timing_unstable" if result["timing"]["status"] == "unstable"
                              else "passed"), stage="complete")
        save(result_path, result)
        return 0 if result["status"] == "passed" else 3
    except Exception as exc:
        stage = result["stage"]
        status = {"compile": "compile_failed", "timing": "timing_failed"}.get(stage, "platform_error")
        result.update(status=status, error=repr(exc))
        if stage in ("compile", "correctness", "timing"):
            result[stage].update(status="failed", seconds=time.perf_counter() - started)
        traceback.print_exc()
        save(result_path, result)
        return 1


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1]))
