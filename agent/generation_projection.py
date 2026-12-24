"""Public long-K projection witnesses for contract-source trials."""
import argparse
import json
import math
import os
from pathlib import Path

from agent.generation_evidence import checked, read, ref
from runner.contract import ROOT
from runner.process import save

TASK = "matmul_bias_silu_v1"
SPEC = ROOT / "configs/matmul_bias_silu_public_projection_v1.json"
PREFIX = "PUBLIC_PROJECTION="


def protocol(option, task):
    if task != TASK or option.get("mode") not in ("basic", "observed_orders"):
        raise ValueError("invalid public projection task or mode")
    if option.get("sha256") != ref(SPEC)["sha256"]:
        raise ValueError("public projection specification changed")
    return read(SPEC)


def context(payload, option):
    if option is None:
        return payload
    spec = protocol(option, payload["task"]["task_key"])
    public = {"axes": spec["axes"], "shapes": [r["shape"] for r in spec["cases"]],
              "check": "These are public additional development cases. The reference uses the full FP32 GEMM for the actual shape, followed by the two contract FP16 rounding boundaries. Cover previously unseen sizes."}
    if option["mode"] == "observed_orders":
        public["order_observations"] = [
            {"shape":r["shape"], "reference":r["formal"], "serial_FP32":r["forward"],
             "kernel":r["measured_kernel"], "sample":r["counts"]} for r in spec["cases"]]
        public["interpretation"] = (
            "For both observed skinny long-K projections the library trace shows GSU4 and depth 16. "
            "A model of four FP32 partial sums, each processing every fourth consecutive 16-element K tile "
            "in ascending order, matched all sampled FP32 points under some order of merging the four partials. "
            "A fixed forward merge matched every sampled FP16 C in the first survey. Final C must be rounded "
            "only after combining partial sums. Consider a geometry-dependent accumulation path for similar "
            "long reductions. For ordinary shorter development shapes a single forward accumulation is independently "
            "supported. Use a general rule, handle every tail, and keep the original output ABI."
        )
    return {**payload, "public_projection": public}


def run_source(source, plan, spec):
    import torch
    from agent.generation_abi_validation import kernel_only_guard
    from runner.compiler import load_candidate
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    from runner.weekly import tensor_hash, inspect_output

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    task = get_task_adapter(TASK).task
    device = verify_assigned_device()
    source_path = Path(source)
    source_root = Path("/candidate") if str(source_path).startswith("/candidate/") else source_path.parent
    module = load_candidate(source_path, source_root=source_root)
    rows = []
    for case in spec["cases"]:
        m, n, k = case["shape"]
        i, j = case["position"]
        cpu = task.reference.make_inputs(dict(M=m, N=n, K=k, seed=case["seed"], pattern="uniform"))
        cpu[2][j] = case["bias"]
        sha = tensor_hash(*cpu)
        if sha != case["input_sha256"]:
            raise ValueError("public input digest mismatch")
        a, b, bias = (t.cuda() for t in cpu)
        old = tuple(t.clone() for t in (a,b,bias))
        product = a.float() @ b.float()
        c = product.half()
        d = (c.float() + bias.float()).half()
        expected = torch.nn.functional.silu(d.float()).half()
        row = {"shape":case["shape"], "position":[i,j], "input_sha256":sha,
               "formal":{name:t[i,j].item() for name,t in (("P",product),("C",c),("D",d),("Y",expected))}}
        out = torch.full_like(expected, float("nan"))
        try:
            kernel = module.build(m, n, k, **plan)
            if not callable(kernel) or getattr(kernel, "out_idx", None) not in (None, []):
                raise ValueError("kernel must take caller-owned output")
            with kernel_only_guard():
                kernel(a,b,bias,out)
            torch.cuda.synchronize()
        except Exception as error:
            row["check"] = {"status":"source_error","reason":type(error).__name__,"error":str(error)[-1000:]}
        else:
            observed = out[i,j].item()
            row["observed_Y"] = observed if math.isfinite(observed) else None
            row["check"] = inspect_output((a,b,bias),old,out,expected,atol=task.atol,rtol=task.rtol)
        rows.append(row)
    return {"pci":device["pci_bus_id"], "rows":rows}


def verdict(rows, spec):
    if len(rows) != len(spec["cases"]):
        raise ValueError("missing public projection observation")
    for row, case in zip(rows, spec["cases"]):
        if any(row[k] != case[k] for k in ("shape","position","input_sha256")):
            raise ValueError("public projection observation differs from its frozen input")
        if not all(math.isfinite(row["formal"][k]) for k in ("P","C","D","Y")):
            raise ValueError("invalid formal projection observation")
    return all(row["check"]["status"] == "provisional_pass" for row in rows)


def check(directory, state, candidate, option):
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from runner.device import assigned_pci_bus_id

    spec = protocol(option, state["task"])
    cmd, bind = container(directory, memory="6g")
    for name in ("agent", "tasks/task_catalog.json", "tasks/" + TASK):
        bind(ROOT / name, ROOT / name)
    host_mode = os.environ.get("HLK_ISOLATION_MODE") == "host"
    if host_mode:
        source_arg = str(candidate.directory / "source" / candidate.manifest["entry"])
        projection_arg = str(SPEC)
    else:
        bind(candidate.directory/"source","/candidate")
        bind(SPEC, "/projection.json")
        source_arg = "/candidate/" + candidate.manifest["entry"]
        projection_arg = "/projection.json"
    with device_slot(wait_seconds=900) as slot:
        old_projection = os.environ.get("HLK_PUBLIC_PROJECTION_PATH")
        os.environ["HLK_PUBLIC_PROJECTION_PATH"] = projection_arg
        try:
            log = run_container(directory,cmd,["-m","agent.generation_projection","--source",
                source_arg,"--plan",json.dumps(state["plan"])],600,slot)
        finally:
            if old_projection is None:
                os.environ.pop("HLK_PUBLIC_PROJECTION_PATH", None)
            else:
                os.environ["HLK_PUBLIC_PROJECTION_PATH"] = old_projection
    reply = observation(log)
    if reply["pci"] != assigned_pci_bus_id():
        raise ValueError("public projection ran on a different physical card")
    data = dict(**reply, spec=ref(SPEC), worker=ref(Path(__file__)), candidate=candidate.id,
                manifest=candidate.manifest_sha256, plan=state["plan"], log=ref(log), passed=verdict(reply["rows"],spec))
    path = directory/"report.json"
    save(path,data)
    return ref(path),data


def observation(log):
    replies = [json.loads(line[len(PREFIX):]) for line in log.read_text().splitlines() if line.startswith(PREFIX)]
    if len(replies) != 1:
        raise ValueError("expected one public projection worker observation")
    return replies[0]


def verify(binding, state, candidate, option):
    spec = protocol(option,state["task"])
    data = read(checked(binding))
    raw = observation(checked(data["log"]))
    if (data["spec"] != ref(SPEC) or data["worker"] != ref(Path(__file__))
            or data["candidate"] != candidate.id or data["manifest"] != candidate.manifest_sha256
            or data["plan"] != state["plan"] or data["pci"] != state["validation_pci"]
            or raw != {"pci":data["pci"],"rows":data["rows"]}
            or data["passed"] is not True or not verdict(raw["rows"],spec)):
        raise ValueError("public projection delivery evidence mismatch")


def feedback(data, mode):
    points = []
    for row in data["rows"]:
        if row["check"]["status"] == "provisional_pass":
            continue
        point = {k:row[k] for k in ("shape","position","observed_Y","check") if k in row}
        point["expected_Y"] = row["formal"]["Y"]
        if mode == "observed_orders":
            point["formal_stages"] = row["formal"]
        points.append(point)
    return {"kind":"public_projection","points":points,"candidate_intermediates":"unobserved"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--plan",required=True)
    args = parser.parse_args()
    projection_path = os.environ.get("HLK_PUBLIC_PROJECTION_PATH", "/projection.json")
    print(PREFIX + json.dumps(run_source(args.source,json.loads(args.plan),read(projection_path)),allow_nan=False))
