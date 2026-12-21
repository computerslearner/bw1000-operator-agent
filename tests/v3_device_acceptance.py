"""Exercise the public V3 build API end to end in a device_pool subprocess."""

import importlib
import sys
from pathlib import Path

import torch

from agent.v3_model import freeze, read
from optimization.v3_delivery import build
from optimization.v3_space import ROWS, SPEC
from runner.device import verify_assigned_device
from runner.v3_worker import inputs
from runner.weekly import check_call, load_contract


def verify_one(root, task, sid, row):
    kernel = build(root, task.key, *ROWS[task.key][sid]["values"])
    xs = tuple(x.to("cuda") for x in inputs(task, row))

    def invoke(*args):
        out = torch.full(
            task.output_shape(args), float("nan"), device="cuda", dtype=getattr(torch, task.output_dtype)
        )
        kernel(*args, out)
        return out

    result = check_call(task, invoke, xs, atol=task.atol, rtol=task.rtol)
    if result["status"] != "provisional_pass":
        raise ValueError((task.key, sid, result))
    return result


@torch.inference_mode()
def check(root, output):
    device = verify_assigned_device()
    if device["pci_bus_id"].lower() != read(root / "hardware.json")["device"]["pci_bus_id"].lower():
        raise ValueError("wrong device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    checks = {}
    for key, shapes in ROWS.items():
        task = importlib.import_module("tasks." + key + ".reference").TASK
        rows, _ = load_contract(task, "all", shape_spec=SPEC)
        checks[key] = {}
        for sid in shapes:
            row = next(r for r in rows if r["shape_id"] == sid and r["seed"] == 2027)
            checks[key][sid] = verify_one(root, task, sid, row)
        print(key, len(shapes), "passed", flush=True)
    freeze(output, dict(device=device, checks=checks))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
