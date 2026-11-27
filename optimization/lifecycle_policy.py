"""Evaluate source-structure choices from a frozen development fit on unseen shapes."""
import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from analysis.fusion_liveness import features
from analysis.study_summary import verified
from optimization.candidates import CandidateStore
from optimization.fusion_search import materialize
from optimization.jobs import device_slot
from optimization.thesis_study import plan, record
from runner.compiler import build_shapes
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.environment import pci_load_window
from runner.observation import digest
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, check_lifecycle, make_timed_calls, tensor_hash


def vector(task, shape, variant, live):
    row = features(task, shape, variant["strategy"], tile=variant["tile"], threads=variant["threads"])
    quantities = [*shape, row["read_write_bytes"], row["kernel_launches"], row["padded_elements"]]
    if live:
        quantities.extend(row["peak_bytes"].get(layer, 0)
                          for layer in ("global_temporary", "shared_logical", "fragment_logical"))
    return [math.log1p(value) for value in quantities]


def predict(task, variants, observations, shape, live):
    samples = np.array([vector(task, dims, variants[strategy]["variant"], live)
                        for strategy, dims, _ in observations])
    target = np.log([us for _, _, us in observations])
    center = samples.mean(axis=0)
    scale = samples.std(axis=0)
    scale[scale < 1e-10] = 1
    x = (samples - center) / scale
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (target - target.mean()))
    costs = {}
    for strategy, binding in variants.items():
        values = vector(task, shape, binding["variant"], live)
        costs[strategy] = math.exp(target.mean() + ((values - center) / scale) @ weights)
    return {"strategy": min(costs, key=lambda name: (costs[name], name)), "predicted_us": costs}


def freeze(folder):
    protocol = plan(folder)
    root = folder / "lifecycle-policy"
    root.mkdir(exist_ok=True)
    file = root / "freeze.json"
    if file.exists():
        stored = record(file)
        if stored["code_sha256"] != digest(Path(__file__)) or stored["protocol_sha256"] != digest(folder/"protocol.json"):
            raise ValueError("lifecycle policy or study changed after registration")
        return root, stored
    new_shapes = {"residual_rmsnorm_v1": [[24, 448], [89, 1985]],
                  "matmul_bias_silu_v1": [[80, 160, 224], [137, 213, 179]]}
    independent = record(folder/"independent-baselines/freeze.json")
    source = record(folder/"lifecycle_validation.json")
    spec = {"scope": "held-out engineering source-structure selection", "registered_unix": time.time(),
            "protocol_sha256": digest(folder/"protocol.json"), "code_sha256": digest(Path(__file__)),
            "liveness_model_sha256": digest(ROOT/"analysis/fusion_liveness.py"),
            "ridge_penalty": 1.0, "input_seeds": [4211, 6551], "timing_seed": 4211, "order_seed": 313,
            "cpu": [16], "tasks": {}}
    for task_name, shapes in new_shapes.items():
        variants = {}
        samples = []
        for name, ref in sorted(source["tasks"][task_name]["variants"].items()):
            binding = ref["validation"]
            data = verified(binding["path"], binding["sha256"])
            if data["status"] != "provisional_pass" or len(data["shapes"]) != 8:
                raise ValueError("incomplete lifecycle training data")
            variants[name] = {"validation": binding, "variant": data["variant"], "candidate": data["candidate"]}
            samples.extend((name, row["shape"], row["wall_us"]) for row in data["shapes"].values())
        observed = {tuple(dims) for _, dims, _ in samples}
        observed.update(tuple(s) for s in independent["tasks"][task_name]["shapes"] + protocol["holdout"][task_name])
        if any(tuple(shape) in observed for shape in shapes):
            raise ValueError("preselected engineering shapes overlap prior observations")
        decisions = [{"shape": shape, "off": predict(task_name, variants, samples, shape, False),
                      "on": predict(task_name, variants, samples, shape, True)} for shape in shapes]
        spec["tasks"][task_name] = {"variants": variants, "decisions": decisions}
    save(file, spec)
    return root, spec


@torch.inference_mode()
def measure(folder, root, spec, key, decision):
    shape = decision["shape"]
    result_dir = root / key / "x".join(map(str, shape))
    result_dir.mkdir(parents=True, exist_ok=True)
    report = result_dir / "report.json"
    checksum = digest(root/"freeze.json")
    if report.exists():
        result = record(report)
        if result["freeze_sha256"] != checksum:
            raise ValueError("previous result is from a different freeze")
        return result
    adapter = get_task_adapter(key)
    task = adapter.task
    _, policy = adapter.load_contract("all")
    tolerance = {k: policy["tolerance"][k] for k in ("atol", "rtol")}
    store = CandidateStore()
    source = ROOT / adapter.default_source
    base = store.register(key, source.parent, source.name)
    original = record(folder/(key+".baseline.json"))
    if base.id != original["candidate"] or digest(ROOT/"analysis/fusion_liveness.py") != spec["liveness_model_sha256"]:
        raise ValueError("registered source or feature extractor differs")
    variants = spec["tasks"][key]["variants"]
    dims = dict(zip(task.dimensions, shape))
    key_shape = task.shape_key(dims)
    result = {"task": key, "shape": shape, "freeze_sha256": checksum, "decision": decision,
              "variants": {}, "status": "checking", "input_hashes": {}, "compared": {}}
    with device_slot(wait_seconds=900):
        result["device"] = verify_assigned_device()
        if result["device"] != verified(original["evaluation"], original["evaluation_sha256"])["device"]:
            raise ValueError("assigned device differs from training")
        if sorted(os.sched_getaffinity(0)) != spec["cpu"]:
            raise ValueError("CPU differs from registration")
        result["load_before"] = pci_load_window(result["device"]["pci_bus_id"])
        inputs = {}
        for pattern, seed in ([("uniform", s) for s in spec["input_seeds"]] + [("tail_probe", 0)]):
            cpu = task.reference.make_inputs({**dims, "pattern": pattern, "seed": seed})
            inputs[pattern, seed] = tuple(t.to("cuda") for t in cpu)
            result["input_hashes"][f"{pattern}-{seed}"] = tensor_hash(*cpu)
        calls = {}
        order = list(variants)
        random.Random(spec["order_seed"]).shuffle(order)
        for name in order:
            row = variants[name]
            verified(row["validation"]["path"], row["validation"]["sha256"])
            variant = row["variant"]
            candidate = materialize(store, key, base, variant)
            if candidate.id != row["candidate"]:
                raise ValueError("freshly materialized source differs from training")
            work = result_dir / name
            work.mkdir(exist_ok=True)
            snapshot = work/"bundle"
            entry = candidate.materialize(snapshot)
            plan_args = {k: variant[k] for k in ("block", "threads")}
            built, _ = build_shapes(entry, [key_shape], plan_args, work/"kernels", source_root=snapshot/"source")
            def checked(*values):
                return make_timed_calls(task, built, dims, values, poison_output=True)[1]()
            checks = {f"{p}-{s}": check_call(task, checked, values, **tolerance) for (p,s), values in inputs.items()}
            values = inputs["uniform",spec["timing_seed"]]
            checks["output_lifecycle"] = check_lifecycle(task, checked, values, **tolerance)
            result["variants"][name] = {"candidate": candidate.id, "plan": variant, "checks": checks}
            if all(c["status"] == "provisional_pass" for c in checks.values()):
                calls[name] = make_timed_calls(task, built, dims, values)[1]
        reference = decision["off"]["strategy"]
        chosen = decision["on"]["strategy"]
        if reference in calls:
            for name in order:
                if name in calls:
                    pair = benchmark_weekly_pair(calls[reference], calls[name])
                    result["compared"][name] = pair
        result["status"] = "measured" if len(result["compared"]) == len(variants) else "correctness_failed"
        if chosen in result["compared"]:
            result["off_over_on"] = result["compared"][chosen]["wall_speedup"]
        result["load_after"] = pci_load_window(result["device"]["pci_bus_id"])
        save(report, result)
    return result


def run(folder):
    root, spec = freeze(folder)
    rows = []
    for key, task in spec["tasks"].items():
        for item in task["decisions"]:
            result = measure(folder, root, spec, key, item)
            path = root/key/"x".join(map(str,item["shape"]))/"report.json"
            rows.append({"task": key, **item, "status": result["status"], "off_over_on": result.get("off_over_on"),
                         "same_source": item["off"]["strategy"] == item["on"]["strategy"],
                         "ratios_vs_off": {name: pair["wall_speedup"] for name,pair in result["compared"].items()},
                         "report": str(path), "sha256": digest(path)})
            save(root/"results.json", {"freeze_sha256": digest(root/"freeze.json"), "expected": 4, "rows": rows})
            print(key, item["shape"], result["status"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    folder = cli.parse_args().study.resolve()
    torch.set_num_threads(1)
    with device_slot(folder/".lifecycle-policy.lock"):
        run(folder)
