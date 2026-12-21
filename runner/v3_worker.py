"""One BW1000 process. Checks numerical contracts before independent complete-call timing."""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import tilelang
import torch

from optimization.candidates import CandidateStore, task_contract_hash
from optimization.v2_contract import reduce_probe, softmax_probe
from optimization.v3_space import ROWS, SPEC, geometry, sha, source
from runner.compiler import load_candidate
from runner.device import verify_assigned_device
from runner.process import save
from runner.timing import benchmark_weekly_pair
from runner.weekly import (
    check_call,
    check_lifecycle,
    load_contract,
    make_timed_calls,
    softmax_row_check,
    tensor_hash,
)


def inputs(task, row):
    if task.key == "reduce_sum_v1" and row["pattern"] in ("cancel_tail", "row_tags", "ones"):
        return reduce_probe(row)
    if task.key == "softmax_v1" and row["pattern"] == "alternating_peak":
        return softmax_probe(row)
    return task.reference.make_inputs(row)


def evaluate(folder, store, task, sid, task_hash, plan, cid, rows, examples):
    shape = tuple(ROWS[task.key][sid]["values"])
    item = {"plan": plan, "candidate": cid, "layout": geometry(task.key, sid, plan), "checks": []}
    candidate = store.load(cid, task_key=task.key, task_hash=task_hash)
    if candidate.files["kernel.py"] != source(task.key, sid, plan).encode():
        raise ValueError("candidate differs from verified template")
    item.update(manifest=candidate.manifest_sha256, source=sha(candidate.files["kernel.py"]))
    path = candidate.directory / "source/kernel.py"
    try:
        kernel = load_candidate(path).build(*shape)
        hip = kernel.get_kernel_source()
        (folder / (plan + ".hip")).write_text(hip)
        item.update(
            hip=sha(hip.encode()),
            mmac="__builtin_hcu_mmac" in hip,
            global_kernels=hip.count("__global__"),
        )
    except Exception as exc:
        return {**item, "status": "compile_failed", "error": repr(exc)[:1600]}, None

    def invoke(*args):
        out = torch.full(
            task.output_shape(args), float("nan"), device="cuda", dtype=getattr(torch, task.output_dtype)
        )
        kernel(*args, out)
        if task.key == "softmax_v1" and not softmax_row_check(out)["passed"]:
            raise ValueError("softmax probability invariant")
        return out

    for n, (row, xs) in enumerate(zip(rows, examples)):
        for fn in [check_call, check_lifecycle] if n == 0 else [check_call]:
            result = fn(task, invoke, xs, atol=task.atol, rtol=task.rtol)
            item["checks"].append(dict(case=row["case_id"], check=fn.__name__, **result))
            if result["status"] != "provisional_pass":
                return {**item, "status": "numeric_or_runtime_failed"}, None
    assert rows[0]["seed"] == 2026
    timed = make_timed_calls(task, {task.shape_key(rows[0]): kernel}, rows[0], examples[0])
    return {**item, "status": "valid"}, timed


def one(folder, store, task, sid, task_hash, requests, rows, first, reverse):
    folder.mkdir(parents=True)
    cpu = [inputs(task, r) for r in rows]
    examples = [tuple(x.to("cuda") for x in xs) for xs in cpu]
    item = {
        "inputs": {r["case_id"]: tensor_hash(*xs) for r, xs in zip(rows, cpu)},
        "contract": task_hash,
        "implementations": {},
        "timings": {},
    }
    calls = {}
    for plan, cid in sorted(requests["candidates"].items()):
        report, functions = evaluate(folder, store, task, sid, task_hash, plan, cid, rows, examples)
        item["implementations"][plan] = report
        if functions:
            calls["torch"], calls[plan] = functions
        else:
            print(
                "rejected",
                task.key,
                sid,
                plan,
                report["status"],
                report.get("error", "")[:140],
                flush=True,
            )
        save(folder / "result.json", item)
    torch.cuda.synchronize()
    pairs = requests["pairs"]
    for a, b in pairs[::-1] if reverse else pairs:
        if a not in calls or b not in calls:
            continue
        if a != "torch" and item["implementations"][a]["hip"] == item["implementations"][b]["hip"]:
            item["timings"][a + "--" + b] = {"same_hip": True}
            continue

        def sample(key, left, right):
            data = benchmark_weekly_pair(calls[left], calls[right])
            path = folder / (key + ".json")
            save(path, data)
            item["timings"][key] = {
                "wall": data["wall_speedup"],
                "event": data["event_speedup"],
                "times": [data[k]["wall_group_mean_us"]["median_us"] for k in ("reference", "candidate")],
                "digest": sha(path.read_bytes()),
            }

        if first:
            for i in range(2):
                key = a + "-aa" + str(i)
                if key not in item["timings"]:
                    sample(key, a, a)
        sample(a + "--" + b, a, b)
    save(folder / "result.json", item)


@torch.inference_mode()
def main(folder):
    folder = folder.resolve()
    os.sched_setaffinity(0, {16})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    root = folder.parents[2]
    device = verify_assigned_device()
    assert (
        device["pci_bus_id"].lower()
        == json.loads((root / "hardware.json").read_bytes())["device"]["pci_bus_id"].lower()
    )
    meta = dict(
        pci=device["pci_bus_id"],
        pid=os.getpid(),
        start=time.time(),
        torch=torch.__version__,
        hip=torch.version.hip,
        tilelang=tilelang.__version__,
        job=sha((folder.parent / "job.json").read_bytes()),
    )
    save(folder / "runtime.json", meta)
    job = json.loads((folder.parent / "job.json").read_bytes())
    store = CandidateStore(root / "candidates")
    for key, shapes in job.items():
        task = importlib.import_module("tasks." + key + ".reference").TASK
        rows, policy = load_contract(task, "all", shape_spec=SPEC)
        assert (task.atol, task.rtol) == tuple(policy["tolerance"][k] for k in ("atol", "rtol"))
        h = task_contract_hash(key, SPEC)
        for sid, spec in shapes.items():
            one(
                folder / key / sid,
                store,
                task,
                sid,
                h,
                spec,
                [r for r in rows if r["shape_id"] == sid],
                folder.name == "w0",
                folder.name == "w1",
            )
        print(folder.parent.name, folder.name, key, len(shapes), "done", flush=True)
    save(folder / "done.json", {**meta, "end": time.time()})


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("device checks require assertions")
    main(Path(sys.argv[1]))
