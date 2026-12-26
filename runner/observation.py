"""Replay saved weekly inputs and reviewed source snapshots for observations."""
import hashlib
import json
from pathlib import Path

from runner.contract import ROOT, hash_files
from runner.task_registry import get_task_adapter


HISTORICAL_ROOTS = {
    Path("/home/ubuntu/hlk"): ROOT,
    Path("/srv/shaowenjie-storage/hlk-runtime"): ROOT / "runtime/workload-cache",
    Path("/dev/shm/hlk-generation-parallel-writes14"): ROOT / "temp/hlk-generation-parallel-writes14",
    Path("/run/user/1000/hlk-operator-repair04"): ROOT / "temp/hlk-operator-repair04",
    Path("/run/user/1000/hlk-operator-repair05"): ROOT / "temp/hlk-operator-repair05",
}


def evidence_path(value):
    path = Path(value)
    for previous, current in HISTORICAL_ROOTS.items():
        if path.is_relative_to(previous):
            return current / path.relative_to(previous)
    return path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_report(path):
    path = evidence_path(path).resolve()
    if not path.is_relative_to(ROOT / "reports/evaluations") or path.name != "report.json":
        raise ValueError("evaluation report must be inside reports/evaluations")
    raw = path.read_bytes()
    return path, json.loads(raw), hashlib.sha256(raw).hexdigest()


def observation_task(report, *, full=False):
    adapter = get_task_adapter(report.get("task_key"))
    task = adapter.task
    if task is None or any(report.get(key) != value for key, value in adapter.metadata.items()):
        raise ValueError("report must match a registered weekly task")
    scope = report.get("scope_selection")
    if full and scope != "all":
        raise ValueError("comparison requires full development coverage")
    shape_spec = report.get("shape_spec")
    rows, policy = (adapter.load_contract(scope, engineering=report["engineering_context"], shape_spec=shape_spec)
                    if report.get("engineering_context") is not None else adapter.load_contract(scope, shape_spec=shape_spec))
    if (report.get("is_fixture") or report.get("status") != "provisional_pass"
            or report.get("correctness", {}).get("status") != "provisional_pass"
            or report.get("compile", {}).get("status") != "passed"):
        raise ValueError("a reviewed evaluation that passed correctness is required")
    if (adapter.contract_hash(shape_spec) != report.get("task_hash")
            or report.get("tolerance_record") != policy["tolerance"]
            or report.get("timing_protocol_id") != policy["timing_protocol_id"]
            or digest(ROOT / policy["spec_path"]) != policy["spec_sha256"]):
        raise ValueError("task contract, tolerance or timing protocol changed")
    env_files = [ROOT / "env" / name for name in ("environment.json", "packages.txt", "activate.sh")]
    if hash_files(env_files) != report.get("environment_id"):
        raise ValueError("recorded environment changed")
    expected = {row["case_id"]: row for row in rows}
    if shape_spec is None:
        lifecycle = json.loads((task.directory / "cases.json").read_text())["lifecycle"]
        life_id = lifecycle["shape_id"] + "-lifecycle"
        expected[life_id] = {**lifecycle, "case_id": life_id, "pattern": "lifecycle"}
    else:
        from runner.weekly import v2_lifecycle
        lifecycle = v2_lifecycle(task, shape_spec)
        expected[lifecycle["case_id"]] = {**lifecycle, "pattern": "lifecycle"}
    checks = report["correctness"].get("cases", [])
    if (len(checks) != len(expected) or {case.get("case_id") for case in checks} != set(expected)
            or any(case.get("status") != "provisional_pass"
                   or any(case.get(key) != value for key, value in expected[case["case_id"]].items())
                   for case in checks)):
        raise ValueError("recorded correctness cases differ from the task contract")
    records = report.get("inputs", {}).get("cases", {})
    timing_rows = []
    for row in rows:
        if row["pattern"] != "uniform" or row["seed"] != 2026:
            continue
        saved = records.get(row["case_id"], {})
        if any(saved.get(key) != value for key, value in row.items()):
            raise ValueError("saved input record differs from the task contract")
        timing_rows.append(saved)
    if not timing_rows:
        raise ValueError("no approved timing inputs")
    return task, timing_rows


def snapshot_source(report_path, report, destination):
    from runner.compiler import evaluation_source
    from runner.device_package import PACKAGES
    if report.get("execution_backend") == "isolated-device" and not PACKAGES.is_dir():
        raise ValueError("device-only evaluation requires the isolated scoring backend")

    if report.get("source_candidate_id") is None:
        source, _ = evaluation_source({**report, "source": str(report_path.parent / "candidate.py")},
                                      report_path.parent)
        destination.mkdir()
        entry = destination / "candidate.py"
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != report["source_hash"]:
            raise ValueError("evaluation source changed")
        entry.write_bytes(data)
        return entry, None

    from optimization.candidates import valid_digest, verify_bundle
    manifest_digest = report.get("source_manifest_sha256")
    if not valid_digest(manifest_digest):
        raise ValueError("missing or invalid evaluation source manifest hash")
    bundle = report_path.parent / "source_bundle"
    candidate = verify_bundle(bundle, candidate_id=report["source_candidate_id"],
                              task_key=report["task_key"], task_hash=report["task_hash"],
                              manifest_sha256=manifest_digest)
    entry_hash = candidate.manifest["files"][candidate.manifest["entry"]]
    if entry_hash != report["source_hash"]:
        raise ValueError("evaluation entry differs from its source bundle")
    entry = candidate.materialize(destination)
    return entry, destination / "source"


def verify_runtime(report, device):
    from importlib.metadata import version
    import torch

    runtime = {"torch": version("torch"), "tilelang": version("tilelang"), "hip": torch.version.hip}
    if any(runtime[key] != report["runtime"][key] for key in ("torch", "tilelang")):
        raise ValueError("installed frameworks changed since evaluation")
    if report["device"]["pci_bus_id"] != device["pci_bus_id"]:
        raise ValueError("assigned device differs from the approved evaluation")
    return runtime


def saved_inputs(task, row):
    import torch
    from runner.weekly import tensor_hash

    path = evidence_path(row["file"]).resolve()
    if not path.is_relative_to(ROOT / "results/inputs") or digest(path) != row["file_sha256"]:
        raise ValueError("saved input file changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    inputs = tuple(payload[name] for name in task.input_names)
    if tensor_hash(*inputs) != row["input_sha256"]:
        raise ValueError("saved input values changed")
    task.reference.validate_inputs(*inputs)
    return tuple(value.to("cuda") for value in inputs)


def check_observed_call(task, kernels, row, inputs, tolerance):
    from runner.weekly import check_call, make_timed_calls

    def candidate(*values):
        return make_timed_calls(task, kernels, row, values, poison_output=True)[1]()

    return check_call(task, candidate, inputs, atol=tolerance["atol"], rtol=tolerance["rtol"])
