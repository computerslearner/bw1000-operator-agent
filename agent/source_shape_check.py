"""Check a delivered model source against the evaluator's frozen engineering shapes."""
import argparse
import json
import os
from pathlib import Path

from runner.contract import ROOT, report_run_id
from runner.observation import digest
from runner.process import save

SUITE = ROOT / "results/research/optimization-v1/independent-baselines"
PREFIX = "SOURCE_SHAPE_CHECK="


def suite_for(state):
    from agent.generation_evidence import checked, read
    config = read(checked(state["config"]))
    bound = config.get("engineering_freeze")
    if bound is not None:
        path = checked(bound).resolve()
        canonical = (ENGINEERING_SUITE / "freeze.json").resolve()
        if path == canonical:
            return ENGINEERING_SUITE
        # Overlay checkouts may bind the same frozen engineering evidence from
        # the server's maintained evidence root.  The digest is the identity,
        # so accept that owner path without copying the full evidence tree.
        if path.is_file():
            if canonical.is_file() and digest(path) != digest(canonical):
                raise ValueError("engineering freeze digest differs from the maintained suite")
            return path.parent
        raise ValueError("unrecognized engineering suite")
    if state["task"] == "swiglu_fp16_v1":
        return ENGINEERING_SUITE
    return SUITE


ENGINEERING_SUITE = ROOT / "results/research/generation-engineering-v1"


def cases_for(task, freeze):
    spec = freeze["tasks"][task]
    if "cases" in spec:
        return spec["cases"]
    cases = []
    for index, shape in enumerate(spec["shapes"], 1):
        for pattern in freeze["patterns"]:
            for seed in freeze["seeds"] if pattern == "uniform" else [0]:
                key = f"H{index}-{pattern}-{seed}"
                cases.append({"id":key, "shape":shape, "pattern":pattern, "seed":seed,
                              "lifecycle":pattern == "uniform" and seed == freeze["timing_seed"]})
    return cases


def digest_inputs(hashes):
    from hashlib import sha256
    return sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_rows(rows, cases, hashes):
    expected = {case["id"]:case for case in cases}
    if not expected or len(expected) != len(cases) or set(hashes) != set(expected):
        raise ValueError("frozen case identities or input hashes incomplete")
    if len(rows) != len(cases) or {row["id"] for row in rows} != set(expected):
        raise ValueError("incomplete or repeated engineering case")
    passed = True
    for row in rows:
        case = expected[row["id"]]
        if row["input_sha256"] != hashes[row["id"]] or row["shape"] != case["shape"]:
            raise ValueError("shape or frozen input digest mismatch")
        if ("lifecycle" in row) != case["lifecycle"]:
            raise ValueError("lifecycle coverage differs from frozen cases")
        checks = [row["check"]] + ([row["lifecycle"]] if case["lifecycle"] else [])
        passed = all(check["status"] == "provisional_pass" for check in checks) and passed
    return passed


def run_source(source, spec):
    import torch
    from agent.generation_abi_validation import kernel_only_guard
    from runner.compiler import load_candidate
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    from runner.weekly import check_call, check_lifecycle, tensor_hash

    device = verify_assigned_device()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    task = get_task_adapter(spec["task"]).task
    source_path = Path(source)
    source_root = Path("/candidate") if str(source_path).startswith("/candidate/") else source_path.parent
    module = load_candidate(source_path, source_root=source_root)
    rows = []
    with torch.inference_mode():
        for shape in spec["shapes"]:
            kernel = module.build(*shape, **spec["plan"])
            if not callable(kernel) or getattr(kernel, "out_idx", None) not in (None, []):
                raise ValueError("shape build must return a callable with caller-owned output")

            def call(*inputs):
                out = torch.full(task.output_shape(inputs), float("nan"), device=inputs[0].device,
                                 dtype=getattr(torch, task.output_dtype))
                with kernel_only_guard():
                    kernel(*inputs, out)
                torch.cuda.synchronize()
                return out

            for case in (case for case in spec["cases"] if case["shape"] == shape):
                args = dict(zip(task.dimensions, shape), seed=case["seed"], pattern=case["pattern"])
                tolerance = spec["tolerance"]
                if case.get("witness"):
                    from agent.generation_witnesses import EXACT, make
                    cpu = make(spec["task"], shape, case["witness"])
                    if case["witness"] in EXACT:
                        tolerance = {"atol": 0., "rtol": 0.}
                else:
                    cpu = task.reference.make_inputs(args)
                values = tuple(v.to("cuda") for v in cpu)
                row = {"id":case["id"], "shape":shape, "input_sha256":tensor_hash(*cpu),
                       "check":check_call(task, call, values, **tolerance)}
                if case["lifecycle"]:
                    row["lifecycle"] = check_lifecycle(task, call, values, **spec["tolerance"])
                rows.append(row)
    return {"device":device, "rows":rows}


def verify(run_id):
    from agent.generation import RUNS
    from agent.generation_evidence import read, ref, require_delivery
    from optimization.candidates import CandidateStore
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from runner.task_registry import get_task_adapter

    state = read(RUNS / report_run_id(run_id) / "generation.json")
    delivery = require_delivery(state, independent=True)
    key = state["task"]
    candidate = CandidateStore().load(state["candidate"])
    adapter = get_task_adapter(key)
    suite = suite_for(state)
    freeze = read(suite / "freeze.json")
    source_report = suite / key / "report.json"
    original = read(source_report)
    contract = freeze["tasks"][key]
    if original["freeze_sha256"] != digest(suite / "freeze.json") or original["task"] != key:
        raise ValueError("engineering input report differs from frozen suite")
    if "witness_sha256" in freeze:
        if freeze["witness_sha256"] != digest(Path(__file__).with_name("generation_witnesses.py")):
            raise ValueError("independent witness generator changed")
        if contract["inputs_sha256"] != digest_inputs(original["inputs"]):
            raise ValueError("independent input hashes changed")
        for name in ("contract.md", "tolerance_record.json", "cases.json"):
            if contract["binding"][name] != digest(adapter.directory / name):
                raise ValueError("registered task differs from the frozen engineering contract")
    if contract["binding"]["reference_sha256"] != digest(adapter.directory / "reference.py"):
        raise ValueError("frozen reference differs from task")
    dev, policy = adapter.load_contract("all")
    development = {tuple(row[k] for k in contract["axes"]) for row in dev}
    if any(tuple(shape) in development for shape in contract["shapes"]) or policy["tolerance"] != contract["tolerance"]:
        raise ValueError("engineering shape overlap or tolerance mismatch")

    cases = cases_for(key, freeze)
    spec = {"task":key, "plan":state["plan"], "cases":cases, "shapes":contract["shapes"],
            "tolerance":{k:contract["tolerance"][k] for k in ("atol","rtol")}}
    work = ROOT / "reports/source-shape-checks" / run_id / report_run_id()
    work.mkdir(parents=True, exist_ok=False)
    save(work / "cases.json", spec)
    result = {"run_id":run_id, "task":key, "candidate":candidate.id, "source_hashes":candidate.manifest["files"],
              "plan":spec["plan"], "freeze":ref(suite / "freeze.json"), "input_report":ref(source_report),
              "cases":ref(work / "cases.json"), "verification_module":ref(Path(__file__)),
              "pci":delivery["pci"], "delivery":state["delivery_receipt"]}
    try:
        command, bind = container(work, memory="8g" if suite == ENGINEERING_SUITE else "4g")
        for name in ("agent", "tasks/task_catalog.json", "tasks/" + key):
            bind(ROOT / name, ROOT / name)
        host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
        if host_mode:
            source_arg = str(candidate.directory / "source" / candidate.manifest["entry"])
            cases_arg = str(work / "cases.json")
        else:
            bind(candidate.directory / "source", "/candidate")
            bind(work / "cases.json", "/shape-cases.json")
            source_arg = "/candidate/" + candidate.manifest["entry"]
            cases_arg = "/shape-cases.json"
        with device_slot(wait_seconds=900) as slot:
            log = run_container(work, command, ["-m","agent.source_shape_check","--source",
                source_arg, "--cases", cases_arg], 600, slot)
        replies = [line[len(PREFIX):] for line in log.read_text().splitlines() if line.startswith(PREFIX)]
        if len(replies) != 1:
            raise ValueError("expected one isolated source reply")
        data = json.loads(replies[0])
        if data["device"]["pci_bus_id"] != delivery["pci"]:
            raise ValueError("engineering check ran on a different physical card")
        passed = validate_rows(data["rows"], cases, original["inputs"])
        result.update(rows=data["rows"], passed=passed, status="passed" if passed else "correctness_failed")
    except Exception as error:
        result.update(passed=False, status="verification_error", error=str(error))
    if (work / "process.log").is_file():
        result["log"] = ref(work / "process.log")
    save(work / "report.json", result)
    return work / "report.json", result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id")
    group.add_argument("--source", type=Path)
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    if args.source:
        if not args.cases:
            parser.error("--source requires --cases")
        print(PREFIX + json.dumps(run_source(args.source, json.loads(args.cases.read_bytes()))))
    else:
        path, result = verify(args.run_id)
        print(json.dumps({"report":str(path), "status":result["status"], "error":result.get("error")}))
        raise SystemExit(0 if result["passed"] else 2)
