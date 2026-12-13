"""Development CLI for reviewed local candidates; not an untrusted-code sandbox."""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runner.contract import ROOT, TASK_ID, evaluation_task, hash_files, positive_integer, report_run_id
from runner.environment import child_environment, device_snapshot
from runner.process import run_command, save
from runner.task_registry import get_task_adapter, registered_task_keys


def validate_candidate(source, *, fixture=False):
    path = (ROOT / source).resolve()
    # Resolve the historical entry before snapshotting, so the actual backend source is hashed.
    if not fixture and path == ROOT / "kernels/add_relu_fp32.py":
        path = ROOT / "kernels/hcu/add_relu_fp32.py"
    allowed = (ROOT / ("tests/fixtures" if fixture else "kernels")).resolve()
    if not path.is_relative_to(allowed):
        raise ValueError("candidate must be inside the selected project candidate directory")
    if not path.is_file() or path.suffix != ".py" or path.stat().st_size > 131072:
        raise ValueError("candidate must be a Python source file of at most 128 KiB")
    return path


def evaluate_candidate(source, *, block=256, threads=128, check_only=False, fixture=False,
                       task_key=TASK_ID, scope="dcu", source_candidate_id=None, run_id=None, slot_fd=None,
                       engineering_context=None, shape_spec=None):
    adapter = get_task_adapter(task_key)
    if source_candidate_id is None:
        source = validate_candidate(adapter.default_source if source is None else source, fixture=fixture)
    elif source is not None or fixture:
        raise ValueError("registered source candidates cannot be combined with a source path or fixture")
    positive_integer(block, "block")
    positive_integer(threads, "threads")
    if block > 65536 or threads > 1024:
        raise ValueError("plan exceeds this development runner's limits")
    _, policy, task_directory, task_metadata = evaluation_task(task_key, scope)
    if shape_spec is not None:
        _, policy = adapter.load_contract(scope, shape_spec=shape_spec)
    engineering = None
    if engineering_context is not None:
        from runner.engineering import load
        path = Path(engineering_context).resolve()
        engineering = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        load(adapter.task, engineering)
        adapter.load_contract(scope, engineering=engineering, shape_spec=shape_spec)
    task_hash = adapter.contract_hash(shape_spec)
    candidate = None
    if source_candidate_id is not None:
        from optimization.candidates import CandidateStore
        candidate = CandidateStore().load(source_candidate_id, task_key=task_key, task_hash=task_hash)
    started = time.perf_counter()
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    run_id = report_run_id(run_id, now=now)
    directory = ROOT / "reports/evaluations" / run_id
    directory.mkdir(parents=True)
    provenance = {}
    env = child_environment()
    if candidate is None:
        data = source.read_bytes()
        snapshot = directory / "candidate.py"
        snapshot.write_bytes(data)
        source_hash = hashlib.sha256(data).hexdigest()
    else:
        snapshot = candidate.materialize(directory / "source_bundle")
        entry = candidate.manifest["entry"]
        source = candidate.directory / "source" / entry
        source_hash = candidate.manifest["files"][entry]
        provenance = {"source_candidate_id": candidate.id,
                      "source_manifest_sha256": candidate.manifest_sha256}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    plan = {"block": block, "threads": threads}
    environment_id = hash_files([ROOT / "env/environment.json", ROOT / "env/packages.txt",
                                 ROOT / "env/activate.sh"])
    identity = json.dumps({"source": source_candidate_id or source_hash, "plan": plan, "task": task_hash,
                           "environment": environment_id}, sort_keys=True).encode()
    request = {"task_key": task_key, "scope": scope, "run_id": run_id, **provenance,
               "candidate_id": hashlib.sha256(identity).hexdigest()[:16], "source": str(snapshot), "source_hash": source_hash, "task_hash": task_hash,
               "plan": plan, "check_only": bool(check_only), "environment_id": environment_id}
    if engineering is not None:
        request["engineering_context"] = engineering
    if shape_spec is not None:
        request["shape_spec"] = str(adapter._shape_spec_path(shape_spec))
    (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    before = device_snapshot()
    process = run_command([sys.executable, "-m", "runner.worker", str(directory / "request.json")],
                          directory / "worker.log", timeout_seconds=policy["worker_timeout_seconds"],
                          output_limit_bytes=policy["output_limit_bytes"], env=env,
                          pass_fds=() if slot_fd is None else (slot_fd,))
    after = device_snapshot()
    worker_path = directory / "worker_result.json"
    result = json.loads(worker_path.read_text()) if worker_path.exists() else {
        "status": "platform_error", "stage": "startup", "error": "worker produced no report",
        "compile": {"status": "not_run"}, "correctness": {"status": "not_run"},
        "timing": {"status": "not_run"}}
    if process["status"] in ("timed_out", "output_limit", "log_error"):
        result["status"] = process["status"]
    elif result["status"] == "running" or (result["status"] in ("passed", "provisional_pass") and process["returncode"] != 0):
        result["status"] = "platform_error"
    report = {"schema_version": "1.0", "run_id": run_id, "created_at": now.isoformat(),
              **task_metadata, **provenance, "task_hash": task_hash,
              "candidate_id": hashlib.sha256(identity).hexdigest()[:16],
              "source_path": str(source), "source_hash": source_hash, "plan": plan,
              "environment_id": environment_id,
              "runner_hash": hash_files(list((ROOT / "runner").glob("*.py"))),
              "is_fixture": fixture, **result,
              "process": process, "device_before": before, "device_after": after,
              "profile": {"status": "not_collected", "reason": "separate diagnostic invocation"},
              "formal_performance_eligible": False,
              "scope": "reviewed local development code; no security sandbox",
              "decision": "not_ranked_fixture" if fixture else "development_only",
              "cost": {"candidate_attempts": 1, "model_tokens": 0,
                       "total_wall_seconds": time.perf_counter() - started}}
    if shape_spec is not None:
        report["shape_spec"] = str(adapter._shape_spec_path(shape_spec))
        report["shape_set_version"] = policy.get("shape_set_version")
        report["shape_set_sha256"] = policy.get("shape_set_sha256")
    path = directory / "report.json"
    save(path, report)
    return report, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    candidates = parser.add_mutually_exclusive_group()
    candidates.add_argument("--candidate")
    candidates.add_argument("--candidate-id", dest="source_candidate_id")
    parser.add_argument("--list-tasks", action="store_true", help="list executable task contracts")
    parser.add_argument("--task", dest="task_key", choices=registered_task_keys(), default=TASK_ID)
    parser.add_argument("--scope", choices=("dcu", "all"), default="dcu")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--engineering-context", help="frozen supplemental engineering shapes")
    parser.add_argument("--shape-spec", help="registered v2 shape specification")
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--slot-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps([get_task_adapter(key).describe() for key in registered_task_keys()],
                         ensure_ascii=False, indent=2))
        return 0
    try:
        report, path = evaluate_candidate(args.candidate, block=args.block, threads=args.threads,
                                          check_only=args.check_only, fixture=args.fixture,
                                          task_key=args.task_key, scope=args.scope,
                                          source_candidate_id=args.source_candidate_id, run_id=args.run_id,
                                          slot_fd=args.slot_fd, engineering_context=args.engineering_context,
                                          shape_spec=args.shape_spec)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"status": report["status"], "report": str(path)}, ensure_ascii=False))
    return 0 if report["status"] in ("passed", "provisional_pass") else 2


if __name__ == "__main__":
    raise SystemExit(main())
