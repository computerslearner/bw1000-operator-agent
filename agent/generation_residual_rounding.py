"""Exact FP16 residual-sum witnesses on the engineering shapes of a generated callable."""
import argparse
import json
import math
from pathlib import Path

from runner.contract import ROOT, report_run_id
from runner.process import save

TASK = "residual_rmsnorm_v1"
EXPECTED = {"numerator": (0.75, 0.75048828125), "statistic": (1.0, 0.99951171875)}
PREFIX = "RESIDUAL_ROUNDING="


def probe(kernel, shape, reference, device="cuda"):
    import torch
    from agent.generation_abi_validation import kernel_only_guard

    rows = []
    for name, (correct, omitted) in EXPECTED.items():
        x = torch.full(shape, 0.5, dtype=torch.float16, device=device)
        residual = torch.full_like(x, 0 if name == "numerator" else 2**-12)
        residual[:, 0] = 2**-12 if name == "numerator" else 0
        gamma = torch.full((shape[1],), correct, dtype=x.dtype, device=device)
        expected = reference(x, residual, gamma)
        pre = x.float() + residual.float()
        u = pre.half().float()
        numerator, statistic = (pre, u) if name == "numerator" else (u, pre)
        alternative = (numerator * torch.rsqrt(statistic.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()).half()
        if not bool((expected == correct).all()) or float(alternative[0, 0]) != omitted:
            raise ValueError("rounding witness no longer distinguishes the registered contract")
        out = torch.full_like(x, float("nan"))
        with kernel_only_guard():
            kernel(x, residual, gamma, out)
        first = float(out[0, 0])
        rows.append({"shape": shape, "consumer": name, "expected": correct, "omitted": omitted,
                     "observed": first if math.isfinite(first) else None,
                     "different_elements": int((out != expected).sum().item())})
    return rows


def validate(rows, shapes):
    keys = {(tuple(shape), name) for shape in shapes for name in EXPECTED}
    if not keys or len(rows) != len(keys) or {(tuple(r["shape"]), r["consumer"]) for r in rows} != keys:
        raise ValueError("missing or repeated residual rounding witness")
    passed = True
    for row in rows:
        expected, omitted = EXPECTED[row["consumer"]]
        count = row["different_elements"]
        actual = row["observed"]
        if (row["expected"], row["omitted"]) != (expected, omitted):
            raise ValueError("residual rounding reference changed")
        if type(count) is not int or not 0 <= count <= math.prod(row["shape"]):
            raise ValueError("invalid residual output difference count")
        if actual is not None and (type(actual) not in (float, int) or not math.isfinite(actual)):
            raise ValueError("invalid residual output observation")
        if count == 0 and actual != expected:
            raise ValueError("residual rounding observation disagrees with difference count")
        passed = passed and count == 0
    return passed


def worker(source, spec):
    import torch
    from runner.compiler import load_candidate
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter

    device = verify_assigned_device()
    reference = get_task_adapter(TASK).task.reference.reference
    module = load_candidate(source, source_root=source.parent)
    rows = []
    with torch.inference_mode():
        for shape in spec["shapes"]:
            kernel = module.build(*shape, **spec["plan"])
            if not callable(kernel) or getattr(kernel, "out_idx", None) not in (None, []):
                raise ValueError("residual source violates the output ABI")
            rows.extend(probe(kernel, shape, reference))
    return {"device": device["pci_bus_id"], "rows": rows}


def checked_run(folder, binding, plan, previous):
    from agent.generation_evidence import checked, read, ref
    from optimization.candidates import CandidateStore
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot

    shapes = read(checked(binding["freeze"]))["tasks"][TASK]["shapes"]
    contract = {**binding, "rounding_worker": ref(Path(__file__)), "shapes": shapes, "plan": plan}
    old = read(checked(previous)) if previous else {}
    if old.get("contract") == contract:
        log = checked(old["log"])
    else:
        work = ROOT / "reports/source-shape-checks" / folder.name / report_run_id()
        work.mkdir(parents=True, exist_ok=False)
        candidate = CandidateStore().load(binding["candidate"])
        if candidate.manifest["files"] != binding["source_hashes"]:
            raise ValueError("residual rounding source binding mismatch")
        spec = work / "cases.json"
        save(spec, {"shapes": shapes, "plan": plan})
        cmd, bind = container(work, memory="4g")
        for name in ("agent", "tasks/task_catalog.json", "tasks/" + TASK):
            bind(ROOT / name, ROOT / name)
        bind(candidate.directory / "source", "/candidate")
        bind(spec, "/cases.json")
        with device_slot(wait_seconds=900) as slot:
            log = run_container(work, cmd, ["-m", "agent.generation_residual_rounding",
                "--source", "/candidate/" + candidate.manifest["entry"], "--cases", "/cases.json"], 600, slot)
    replies = [json.loads(line[len(PREFIX):]) for line in log.read_text().splitlines() if line.startswith(PREFIX)]
    if len(replies) != 1 or replies[0]["device"] != binding["pci"]:
        raise ValueError("missing residual rounding observation on the bound device")
    rows = replies[0]["rows"]
    passed = validate(rows, shapes)
    result = {"contract": contract, "log": ref(log), "rows": rows, "passed": passed}
    if old.get("contract") == contract:
        if old != result:
            raise ValueError("cached residual rounding result differs from worker output")
        return previous, passed
    path = work / "rounding.json"
    save(path, result)
    return ref(path), passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    args = parser.parse_args()
    print(PREFIX + json.dumps(worker(args.source, json.loads(args.cases.read_bytes()))))
