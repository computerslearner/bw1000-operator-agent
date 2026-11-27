"""Check installed DTK/PyTorch library implementations of complete fusion contracts."""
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


def vendor_rms(x, residual, gamma):
    return torch.ops.aten.fuse_rmsnorm(x + residual, gamma, 1e-5, False)


def vendor_rms_fp32(x, residual, gamma):
    rounded = (x + residual).float()
    return torch.ops.aten.fuse_rmsnorm(rounded, gamma.float(), 1e-5, False).half()


def gemm_epilogue(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    product = torch.mm(a.float(), b.float()).half()
    return torch.nn.functional.silu(product + bias)


@torch.inference_mode()
def measure(folder, key, label, call, variant=None):
    dest = folder / "fusion-library" / key
    if variant:
        dest = dest / variant
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "report.json"
    adapter = get_task_adapter(key)
    baseline = record(folder/(key+".baseline.json"))
    original = verified(baseline["evaluation"], baseline["evaluation_sha256"])
    task = adapter.task
    rows, policy = adapter.load_contract("all")
    source = ROOT/adapter.default_source
    binding = {"task": key, "implementation": label, "code_sha256": digest(Path(__file__)),
               "baseline": baseline["evaluation_sha256"], "candidate": baseline["candidate"],
               "plan": baseline["plan"], "torch": torch.__version__, "hip": torch.version.hip,
               "scope": "complete call including allocation and all launches"}
    if path.exists():
        saved = record(path)
        expected = dict(binding)
        # Identical original comparisons predate the separate FP32 accumulator arm.
        if variant is None and saved["binding"]["code_sha256"] == "94af1d650827969264fc412dbfb0b22038c40422e5e11791da77305366cae134":
            expected["code_sha256"] = saved["binding"]["code_sha256"]
        if saved["binding"] != expected:
            raise ValueError("fusion library or registered baseline changed")
        return saved
    tolerance = {k: policy["tolerance"][k] for k in ("atol", "rtol")}
    life = record(task.directory/"cases.json")["lifecycle"]["case_id"]
    result = {"binding":binding, "checks":[], "shapes":{}, "status":"checking"}
    if hasattr(call, "graph"):
        result["script_graph"] = str(call.graph)
    with device_slot(wait_seconds=900):
        result["device"] = verify_assigned_device()
        if original["device"] != result["device"]:
            raise ValueError("fusion library device differs")
        result["cpu"] = sorted(os.sched_getaffinity(0))
        result["load_before"] = pci_load_window(result["device"]["pci_bus_id"])
        cases = original["inputs"]["cases"]
        for case_id, check in [(r["case_id"],check_call) for r in rows] + [(life,check_lifecycle)]:
            inputs = saved_inputs(task, cases[case_id])
            try:
                observed = check(task, call, inputs, **tolerance)
            except (RuntimeError, NotImplementedError) as error:
                observed = {"status":"unsupported","error":str(error)[:1400]}
            result["checks"].append({"case_id":case_id, "check":check.__name__, **observed})
        result["status"] = "correctness_failed"
        if all(c["status"] == "provisional_pass" for c in result["checks"]):
            measured = [r for r in rows if r["seed"] == 2026 and r["pattern"] == "uniform"]
            built,_ = build_shapes(source,[task.shape_key(r) for r in measured],baseline["plan"],dest/"kernels")
            for row in measured:
                values = saved_inputs(task,cases[row["case_id"]])
                def checked(*v):
                    return make_timed_calls(task,built,row,v,poison_output=True)[1]()
                if check_call(task, checked, values, **tolerance)["status"] != "provisional_pass":
                    raise ValueError("registered implementation failed the comparison input")
                _, candidate = make_timed_calls(task,built,row,values)
                result["shapes"][row["shape_id"]] = benchmark_weekly_pair(lambda:call(*values),candidate)
            ratios = {sid: v["wall_speedup"] for sid, v in result["shapes"].items()}
            result.update(status="measured", ratios=ratios, geomean=geometric(list(ratios.values())),
                          worst_shape=min(ratios,key=ratios.get))
        result["load_after"] = pci_load_window(result["device"]["pci_bus_id"])
        save(path,result)
    return result


def run(folder):
    protocol = plan(folder)
    choices = [("residual_rmsnorm_v1","DTK aten::fuse_rmsnorm after FP16 residual add",vendor_rms, None),
               ("matmul_bias_silu_v1","TorchScript FP32 torch.mm, FP16 rounding and bias, native FP16 SiLU",
                torch.jit.script(gemm_epilogue), None),
               ("residual_rmsnorm_v1","DTK FP32 fused RMSNorm after FP16 residual add, FP16 output",
                vendor_rms_fp32, "fp32-accumulation")]
    rows = []
    for key, label, call, variant in choices:
        if key not in protocol["spaces"]:
            raise ValueError("missing target fusion task")
        result = measure(folder,key,label,call,variant)
        path = folder/"fusion-library"/key/(variant or "")/"report.json"
        rows.append({"task":key,"implementation":label,"status":result["status"],"checks":len(result["checks"]),
                     "failed_cases":[c["case_id"] for c in result["checks"] if c["status"] != "provisional_pass"],
                     "geomean":result.get("geomean"),"worst_shape":result.get("worst_shape"),
                     "report":str(path),"sha256":digest(path)})
        if len(rows) == len(choices) or not (folder/"fusion-library/results.json").exists():
            save(folder/"fusion-library/results.json",{"protocol_sha256":digest(folder/"protocol.json"),"rows":rows})
        print(key,result["status"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    path = cli.parse_args().study.resolve()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    with device_slot(path/".fusion-library.lock"):
        run(path)
