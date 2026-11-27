"""Benchmark contract-matched PyTorch library paths on the assigned BW1000."""
import json
import os
from pathlib import Path

import torch
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.observation import digest, saved_inputs
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, check_lifecycle, development_inputs


def library_call(task, values):
    if task == "matmul_bias_silu_v1":
        a, b, bias = values
        return torch.nn.functional.silu((torch.mm(a.float(), b.float()).half() + bias).float()).half()
    x, residual, gamma = values
    u = (x + residual).float()
    return torch.nn.functional.rms_norm(u, (u.shape[-1],), gamma.float(), 1e-5).half()


@torch.inference_mode()
def measure(directory, key):
    adapter = get_task_adapter(key)
    task = adapter.task
    rows, policy = adapter.load_contract("all")
    tolerance = {k: policy["tolerance"][k] for k in ("atol", "rtol")}
    torch.set_num_threads(1)
    with device_slot(wait_seconds=900):
        dev = verify_assigned_device()
        previous = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            life, _, inputs = development_inputs(task, rows)
            result = {"task": key, "device": dev, "reference_sha256": digest(task.directory/"reference.py"),
                      "implementation_sha256": digest(Path(__file__)), "input_manifest_sha256": inputs["manifest_sha256"],
                      "cpu_affinity": sorted(os.sched_getaffinity(0)), "reduced_precision_reduction":False,
                      "library": "FP32 torch.mm, FP16 bias add, FP32 SiLU" if key.startswith("matmul") else "torch.nn.functional.rms_norm",
                      "torch_version": torch.__version__, "hip_version":torch.version.hip,
                      "checks": [], "shapes": {}, "status":"checking"}
            path = directory / (key + ".library.json")
            def call(*values):
                return library_call(key, values)
            for row in rows:
                values = saved_inputs(task, inputs["cases"][row["case_id"]])
                result["checks"].append({"id":row["case_id"], **check_call(task, call, values, **tolerance)})
            values = saved_inputs(task, inputs["cases"][life["case_id"]])
            result["checks"].append({"id":"lifecycle", **check_lifecycle(task, call, values, **tolerance)})
            result["status"] = "checked" if all(c["status"] == "provisional_pass" for c in result["checks"]) else "failed"
            save(path,result)
            if result["status"] == "checked":
                for row in rows:
                    if row["pattern"] != "uniform" or row["seed"] != 2026:
                        continue
                    values = saved_inputs(task, inputs["cases"][row["case_id"]])
                    result["shapes"][row["shape_id"]] = benchmark_weekly_pair(
                        lambda: task.reference.reference(*values), lambda: call(*values))
                result["status"] = "diagnostic_measured"
                save(path,result)
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous
    return result["status"]


@torch.inference_mode()
def compare_candidate(directory, key):
    from runner.compiler import build_shapes
    from runner.weekly import make_timed_calls
    from optimization.candidates import CandidateStore
    directory = Path(directory)
    validated = json.loads((directory/(key+".library.json")).read_bytes())
    if validated["status"] != "diagnostic_measured":
        raise ValueError("library path must pass contract first")
    baseline = json.loads((directory/(key+".baseline.json")).read_bytes())
    path = Path(baseline["evaluation"])
    if digest(path) != baseline["evaluation_sha256"]:
        raise ValueError("baseline changed")
    report = json.loads(path.read_bytes())
    adapter = get_task_adapter(key)
    task = adapter.task
    source = ROOT/adapter.default_source
    candidate = CandidateStore().register(key,source.parent,source.name)
    if candidate.id != baseline["candidate"]:
        raise ValueError("only the bound registered template may execute on the host")
    folder = directory/("library-pair-"+key)
    folder.mkdir(exist_ok=True)
    result = {"task":key,"reference":validated["library"],"candidate":candidate.id,
              "plan":report["plan"],"backend":"native TileLang versus native PyTorch",
              "reference_gate_sha256":digest(directory/(key+".library.json")),"shapes":{}}
    with device_slot(wait_seconds=900):
        result["device"] = verify_assigned_device()
        rows, policy = adapter.load_contract("all")
        rows = [r for r in rows if r["pattern"]=="uniform" and r["seed"]==2026]
        previous = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            built,_ = build_shapes(source,[task.shape_key(r) for r in rows],report["plan"],folder/"kernels")
            for row in rows:
                values = saved_inputs(task,report["inputs"]["cases"][row["case_id"]])
                check = check_call(task,lambda *v:make_timed_calls(task,built,row,v,poison_output=True)[1](),
                                   values,atol=policy["tolerance"]["atol"],rtol=policy["tolerance"]["rtol"])
                if check["status"] != "provisional_pass":
                    raise ValueError(str(check))
                _,call = make_timed_calls(task,built,row,values)
                result["shapes"][row["shape_id"]] = benchmark_weekly_pair(lambda:library_call(key,values),call)
            result["status"] = "diagnostic_measured"
            save(folder/"report.json",result)
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous
    return folder/"report.json"


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("--pair", action="store_true", help="measure a verified library path against the registered candidate")
    args = cli.parse_args()
    for name in ("residual_rmsnorm_v1", "matmul_bias_silu_v1"):
        print(name, (compare_candidate if args.pair else measure)(args.study, name), flush=True)
