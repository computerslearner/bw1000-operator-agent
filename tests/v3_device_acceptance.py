"""Exercise the public V3 build API end to end in a device_pool subprocess."""

import argparse
import importlib
from pathlib import Path

import torch

from agent.v3_model import freeze, read
from optimization.v3_delivery import build
from optimization.v3_space import ROWS, SPEC
from runner.device import verify_assigned_device
from runner.v3_worker import inputs
from runner.weekly import check_call, load_contract


def verify_one(task, row, kernel):
    xs = tuple(x.to("cuda") for x in inputs(task, row))

    def invoke(*args):
        out = torch.full(
            task.output_shape(args), float("nan"), device="cuda", dtype=getattr(torch, task.output_dtype)
        )
        kernel(*args, out)
        return out

    return check_call(task, invoke, xs, atol=task.atol, rtol=task.rtol)


@torch.inference_mode()
def check(root, output, version="release", extra=False, extended=False, research=False):
    device = verify_assigned_device()
    if device["pci_bus_id"].lower() != read(root / "hardware.json")["device"]["pci_bus_id"].lower():
        raise ValueError("wrong device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    checks = {}
    failures = []
    for key, shapes in ROWS.items():
        task = importlib.import_module("tasks." + key + ".reference").TASK
        rows, _ = load_contract(task, "all", shape_spec=SPEC)
        checks[key] = {}
        for sid in shapes:
            row = next(r for r in rows if r["shape_id"] == sid and r["seed"] == 2027)
            kernel = build(root, key, *ROWS[key][sid]["values"], version=version, research=research)
            results = {}
            seeds = range(2026, 2036) if extended else (range(2027, 2032) if extra else [2027])
            for seed in seeds:
                case = dict(row, seed=seed, case_id=f"{sid}-uniform-s{seed}")
                result = verify_one(task, case, kernel)
                if result["status"] != "provisional_pass":
                    failures.append([key, sid, seed])
                results[str(seed)] = result
            checks[key][sid] = results if extra or extended else results["2027"]
        print(key, len(shapes), "checked", flush=True)
    freeze(output, dict(device=device, version=version, checks=checks, failures=failures))
    if failures:
        raise ValueError(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("version", nargs="?", default="release")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--research", action="store_true")
    args = parser.parse_args()
    check(
        args.root.resolve(), args.output.resolve(), args.version, args.extra, args.extended, args.research
    )
