"""Measure the four execution paths of MatMul+Bias+SiLU followed by Residual+RMSNorm."""
import argparse
import csv
import json
import uuid
from pathlib import Path

import torch

from optimization.candidates import CandidateStore
from optimization.fusion_search import materialize, TASKS
from optimization.jobs import device_slot
from runner.compiler import build_shapes
from runner.contract import ROOT, hash_files
from runner.device import verify_assigned_device
from runner.observation import digest
from runner.task_registry import get_task_adapter
from runner.timing import benchmark_weekly_pair
from runner.weekly import tensor_hash
from runner.worker import save


def compile_variants(store, key, shape, directory):
    adapter = get_task_adapter(key)
    source = ROOT / adapter.default_source
    parent = store.register(key, source.parent, source.name)
    strategies = ("separate", "full") if len(shape) == 3 else ("writeback", "retain")
    kernels, artifacts = {}, {}
    for strategy in strategies:
        plan = {"strategy": strategy, "tile": None}
        if strategy == TASKS[key][0]:
            candidate = parent
        else:
            candidate = materialize(store, key, parent, plan)
        folder = directory / strategy
        source = candidate.materialize(folder)
        parameter = {"block": 256, "threads": 128}
        built, records = build_shapes(source, [shape], parameter, folder / "generated", source_root=folder / "source")
        kernels[strategy] = built[shape]
        artifacts[strategy] = {"candidate_id": candidate.id, "manifest_sha256": candidate.manifest_sha256,
                               "plan": parameter, "compile_records": records}
    return kernels, artifacts


@torch.inference_mode()
def fragment(m, n, k, seed, *, library_paths=False, shape_dispatch=False):
    if shape_dispatch and not library_paths:
        raise ValueError("shape dispatch requires the four PyTorch substitution paths")
    if any(not 1 <= axis <= 2048 for axis in (m, n, k)) or m*n*k > 2048**3:
        raise ValueError("fragment shape exceeds development bounds")
    directory = ROOT / "reports/fragments" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    report = {"status": "running", "shape": [m,n,k], "seed": seed,
              "scope": "development", "measurements": {}, "correctness": {},
              "runner_hash": hash_files([Path(__file__), *list((ROOT/"runner").glob("*.py"))])}
    path = directory / "report.json"
    save(path, report)
    with device_slot(wait_seconds=900):
        try:
            import sys
            sys.dont_write_bytecode = True
            report["device"] = verify_assigned_device()
            store = CandidateStore()
            mm, report["matmul"] = compile_variants(store, "matmul_bias_silu_v1", (m,n,k), directory / "matmul")
            norm, report["normalization"] = compile_variants(store, "residual_rmsnorm_v1", (m,n), directory / "norm")
            rng = torch.Generator().manual_seed(seed)
            cpu = [(torch.rand(shape, generator=rng)*2-1).half() for shape in ((m,k),(k,n),(n,),(m,n),(n,))]
            report["input_sha256"] = tensor_hash(*cpu)
            a,b,bias,residual,gamma = [item.to("cuda") for item in cpu]
            from tasks.matmul_bias_silu_v1.reference import reference as ref_mm
            from tasks.residual_rmsnorm_v1.reference import reference as ref_norm
            expected = ref_norm(ref_mm(a,b,bias),residual,gamma)
            variants = {}
            for left in mm:
                for right in norm:
                    def invoke(left=left, right=right):
                        intermediate = torch.empty((m,n),device=a.device,dtype=torch.float16)
                        output = torch.empty_like(intermediate)
                        mm[left](a,b,bias,intermediate)
                        norm[right](intermediate,residual,gamma,output)
                        return output
                    label = left + "_" + right
                    result = invoke()
                    report["correctness"][label] = {
                        "passed": bool(torch.isfinite(result).all()) and
                                  torch.allclose(result.float(), expected.float(), atol=3e-3, rtol=5e-3),
                        "max_abs_error": float((result.float()-expected.float()).abs().max())}
                    variants[label] = invoke
            if library_paths:
                def left():
                    intermediate = torch.empty((m,n),device=a.device,dtype=torch.float16)
                    mm["full"](a,b,bias,intermediate)
                    return intermediate
                def right(u):
                    output = torch.empty_like(u)
                    norm["retain"](u,residual,gamma,output)
                    return output
                if shape_dispatch:
                    front = {(m,n,k): mm["full"]}
                    back = {(m,n): norm["retain"]}
                    def left():
                        key = (a.shape[0], b.shape[1], a.shape[1])
                        intermediate = torch.empty(key[:2], device=a.device, dtype=a.dtype)
                        front[key](a,b,bias,intermediate)
                        return intermediate
                    def right(u):
                        key = tuple(u.shape)
                        output = torch.empty_like(u)
                        back[key](u,residual,gamma,output)
                        return output
                    report["dispatch"] = {"front_key":["M","N","K"],"back_key":["M","N"],
                                          "front":report["matmul"]["full"]["candidate_id"],
                                          "back":report["normalization"]["retain"]["candidate_id"],
                                          "policy":"precompiled fixed implementation selected by live tensor shapes"}
                variants = {"pytorch":lambda:ref_norm(ref_mm(a,b,bias),residual,gamma),
                            "front_only":lambda:ref_norm(left(),residual,gamma),
                            "back_only":lambda:right(ref_mm(a,b,bias)),
                            "both":lambda:right(left())}
                report["correctness"] = {}
                for label, call in variants.items():
                    value = call()
                    report["correctness"][label] = {"passed":bool(torch.isfinite(value).all())
                        and torch.allclose(value.float(),expected.float(),atol=3e-3,rtol=5e-3),
                        "max_abs_error":(value.float()-expected.float()).abs().max().item()}
            if shape_dispatch:
                report["allocator"] = {}
                for label, invoke in variants.items():
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    observed = invoke()
                    torch.cuda.synchronize()
                    report["allocator"][label] = {
                        "peak_additional_bytes":torch.cuda.max_memory_allocated()-before,
                        "live_with_result_bytes":torch.cuda.memory_allocated()-before,
                        "output_bytes":observed.numel()*observed.element_size(),
                        "scope":"PyTorch allocator, diagnostic call outside timing"}
                    del observed
            baseline_label = "pytorch" if library_paths else "separate_writeback"
            if tensor_hash(a,b,bias,residual,gamma) != report["input_sha256"]:
                raise ValueError("fragment mutated an input")
            if not all(result["passed"] for result in report["correctness"].values()):
                raise ValueError("fragment correctness gate failed")
            with (directory / "raw_timing.csv").open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=("path implementation metric round_id sample_id inner_repeats elapsed_us group_total_us").split())
                writer.writeheader()
                for label, invoke in variants.items():
                    measured = benchmark_weekly_pair(variants[baseline_label], invoke)
                    writer.writerows({"path":label,**sample} for sample in measured["samples"])
                    report["measurements"][label] = measured
            report.update(status="diagnostic_measured", baseline=baseline_label)
        except (RuntimeError,ValueError,OSError) as error:
            report.update(status="failed", error=str(error)[:3000])
        finally:
            save(path, report)
    return path, report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("M","N","K"), default=(127,255,129))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--library-paths", action="store_true")
    parser.add_argument("--shape-dispatch", action="store_true")
    args = parser.parse_args()
    path, status = fragment(*args.shape, args.seed, library_paths=args.library_paths,shape_dispatch=args.shape_dispatch)
    print(json.dumps({"status":status,"report":str(path),"sha256":digest(path)}))
    return 0 if status == "diagnostic_measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
