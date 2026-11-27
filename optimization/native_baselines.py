"""Measure native PyTorch alternatives against registered BW1000 kernels on identical inputs."""
import argparse
import os
from pathlib import Path

import torch

from analysis.study_summary import geometric, verified
from optimization.jobs import device_slot
from optimization.thesis_study import plan, record
from runner.compiler import build_shapes
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.environment import pci_load_window
from runner.observation import digest, saved_inputs
from runner.process import save
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import check_call, check_lifecycle, make_timed_calls


def rms(x, gamma):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), gamma, 1e-5)


def layer(x, gamma, beta):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), gamma, beta, 1e-5)


NATIVE = {
    "add_relu_fp16_v1": ("torch.relu(a + b)", lambda a, b: torch.relu(a + b)),
    "reduce_sum_v1": ("torch.sum(dtype=torch.float32)", lambda x: x.sum(-1, keepdim=True, dtype=torch.float32)),
    "softmax_v1": ("torch.softmax(FP16 input)", lambda x: torch.softmax(x, dim=-1)),
    "rmsnorm_v1": ("F.rms_norm(FP16 input and weight)", rms),
    "matmul_v1": ("torch.mm(FP16 inputs)", torch.mm),
    "layernorm_compat_v1": ("F.layer_norm(FP16 input and affine parameters)", layer),
}


@torch.inference_mode()
def measure(folder, key, protocol):
    adapter = get_task_adapter(key)
    task = adapter.task
    rows, policy = adapter.load_contract("all")
    baseline = record(folder / (key + ".baseline.json"))
    original = verified(baseline["evaluation"], baseline["evaluation_sha256"])
    source = ROOT / adapter.default_source
    if digest(source) != protocol["baselines"][key]["sha256"]:
        raise ValueError("registered implementation changed")
    output = folder / ("native-" + key)
    output.mkdir(exist_ok=True)
    path = output / "report.json"
    label, native = NATIVE[key]
    schema = {"task": key, "candidate": baseline["candidate"], "source_sha256": digest(source),
              "evaluation_sha256": baseline["evaluation_sha256"], "code_sha256": digest(Path(__file__)),
              "torch": str(torch.__version__), "hip": torch.version.hip, "native": label,
              "tolerance": policy["tolerance"], "plan": baseline["plan"]}
    if path.exists():
        previous = record(path)
        if previous["binding"] != schema:
            raise ValueError("native baseline identity changed")
        if previous["status"] in ("measured", "correctness_failed"):
            return previous
    result = {"binding": schema, "checks": [], "shapes": {}, "status": "checking"}
    tolerance = {k: policy["tolerance"][k] for k in ("atol", "rtol")}
    life = record(task.directory / "cases.json")["lifecycle"]["case_id"]
    time_rows = [r for r in rows if r["pattern"] == "uniform" and r["seed"] == 2026]
    cases = original["inputs"]["cases"]
    with device_slot(wait_seconds=900):
        device = result["device"] = verify_assigned_device()
        if device != original["device"]:
            raise ValueError("native reference uses a different device")
        result["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        result["load_before"] = pci_load_window(device["pci_bus_id"])
        for row in rows:
            values = saved_inputs(task, cases[row["case_id"]])
            result["checks"].append({"case_id": row["case_id"], **check_call(task, native, values, **tolerance)})
        result["checks"].append({"case_id": "lifecycle", **check_lifecycle(task, native, saved_inputs(task,cases[life]), **tolerance)})
        if any(c["status"] != "provisional_pass" for c in result["checks"]):
            result["status"] = "correctness_failed"
        else:
            built, result["builds"] = build_shapes(source, [task.shape_key(r) for r in time_rows], baseline["plan"], output/"kernels")
            for row in time_rows:
                values = saved_inputs(task, cases[row["case_id"]])
                def checked(*args):
                    return make_timed_calls(task, built, row, args, poison_output=True)[1]()
                valid = check_call(task, checked, values, **tolerance)
                if valid["status"] != "provisional_pass":
                    raise ValueError("registered kernel failed paired input: " + str(valid))
                _, candidate = make_timed_calls(task, built, row, values)
                result["shapes"][row["shape_id"]] = benchmark_weekly_pair(lambda: native(*values), candidate)
            if len(result["shapes"]) != len(original["coverage"]):
                raise ValueError("incomplete native baseline coverage")
            ratios = {k: v["wall_speedup"] for k, v in result["shapes"].items()}
            result.update(status="measured", normal_call_geomean=geometric(list(ratios.values())),
                          worst_shape=min(ratios,key=ratios.get), per_shape=ratios)
        result["load_after"] = pci_load_window(device["pci_bus_id"])
        save(path,result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    folder = cli.parse_args().study.resolve()
    spec = plan(folder)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    with device_slot(folder / ".native.lock"):
        rows = []
        for key in NATIVE:
            r = measure(folder, key, spec)
            path = folder / ("native-" + key) / "report.json"
            rows.append({"task":key, "status":r["status"], "checks":len(r["checks"]),
                         "failed":[c["case_id"] for c in r["checks"] if c["status"] != "provisional_pass"],
                         "geomean":r.get("normal_call_geomean"), "worst_shape":r.get("worst_shape"),
                         "report":str(path), "sha256":digest(path)})
            save(folder / "native_baselines.json", {"protocol_sha256":digest(folder/"protocol.json"),"rows":rows})
            print(key,r["status"],flush=True)
