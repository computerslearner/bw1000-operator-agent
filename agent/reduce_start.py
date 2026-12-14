"""Freeze a model-delivered ReduceSum source for the v2 development search."""
import argparse
import json
from pathlib import Path

from agent.generation import RUNS, deliver
from agent.generation_evidence import require_delivery
from agent.source_scoring import receipt
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, input_geometry, score
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.device import verify_assigned_device
from runner.device_package import prepared_launch_binding
from runner.process import save
from runner.reduce_quality import verify_package
from runner.task_registry import get_task_adapter
from runner.weekly import development_inputs


def freeze(run_id, work, *, prepared=False):
    return freeze_v2(run_id, work, "reduce_sum_v1", prepared=prepared)


def freeze_v2(run_id, work, expected_task, *, prepared=False):
    """Transfer the exact independently delivered source into a v2 task."""
    import torch
    torch.set_num_threads(1)
    binding = prepared_launch_binding() if prepared else None
    work.mkdir(parents=True)
    delivery = deliver(run_id)
    path = RUNS / run_id / "generation.json"
    state = json.loads(path.read_bytes())
    proof = require_delivery(state, independent=True)
    pci = verify_assigned_device()["pci_bus_id"]
    if (state["task"] != expected_task or state["origin"] != "model"
            or not state["requires_direct_source"] or proof["pci"] != pci
            or delivery != state["delivery_receipt"]):
        raise ValueError("unexpected source or generation device")
    adapter = get_task_adapter(state["task"])
    shapes = ROOT / "configs/thesis_dev_v2_shapes.json"
    store = CandidateStore()
    original = store.load(state["candidate"])
    entry = original.manifest["entry"]
    helpers = [name for name in original.files if name != entry]
    candidate = store.register(adapter.key, original.directory / "source", entry, helpers, shape_spec=shapes)
    if candidate.files != original.files:
        raise ValueError("generated source differs from transferred bundle")
    rows, _ = adapter.load_contract("all", shape_spec=shapes)
    with device_slot(wait_seconds=60) as slot:
        _, _, inputs = development_inputs(adapter.task, rows, shape_spec=shapes)
        context = {"task_key": adapter.key, "inputs": inputs, "plan": state["plan"],
                   "device": {"pci_bus_id": pci}, "shape_spec": str(shapes),
                   "task_hash": adapter.contract_hash(shapes)}
        package = compile_package(work / "compile", candidate, context, 240, slot,
                                  cases=input_geometry(adapter.task, inputs))
        args = ["--task", adapter.key, "--scope", "all", "--candidate-id", candidate.id,
                "--shape-spec", str(shapes)]
        for key, value in state["plan"].items():
            args.extend(["--" + key, str(value)])
        record = {"generation": receipt(path), "delivery": delivery, "validation":state["independent_validation"],
                  "shape_spec": receipt(shapes), "candidate": candidate.id, "pci": pci, "launch_binding": binding,
                  "source_sha256": original.manifest["files"][entry], "package": receipt(package)}
        save(work / "handoff.json", record)
        if expected_task == "reduce_sum_v1":
            record["quality"] = verify_package(work / "supplement", package, pci, slot, launch_binding=binding)
        for mode in ("check", "timed"):
            report, data = score(work / mode, "runner.evaluate",
                                 args + (["--check-only"] if mode == "check" else []),
                                 report_run_id(), [package], context, 240, slot, cpu_affinity=[16],
                                 launch_binding=binding)
            if (data["source_candidate_id"] != candidate.id or data["source_hash"] != record["source_sha256"]
                    or data.get("launch_binding") != binding
                    or data["task_hash"] != context["task_hash"] or data["device"]["pci_bus_id"] != pci
                    or data["inputs"] != inputs or data["device_packages"][candidate.id] != record["package"]["sha256"]):
                raise ValueError("scorer binding changed")
            record[mode] = receipt(report)
            if (data["status"] != "provisional_pass" or len(data["correctness"]["cases"]) != len(rows)+1
                    or (expected_task == "reduce_sum_v1" and not record["quality"]["passed"])):
                save(work / "rejected.json", record)
                raise ValueError("G0 failed mandatory quality checks")
        if len(data["timing"]["shapes"]) != 10:
            raise ValueError("incomplete v2 timing")
        save(work / "baseline.json", record)
        return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    cli.add_argument("work", type=Path)
    cli.add_argument("--prepared", action="store_true", help="freeze a separate prepared HIP baseline")
    options = cli.parse_args()
    print(json.dumps(freeze(options.run_id, options.work.resolve(), prepared=options.prepared)["timed"]))
