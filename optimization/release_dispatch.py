"""Prepare a complete operator call on fixed input buffers for BW1000 inference."""
import ctypes
import functools
import importlib
import json
from pathlib import Path

import torch

from optimization.operator_release import MANIFEST
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.device_package import LaunchGraph, prepare_launch
from runner.observation import digest


def checked_member(release, name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT.resolve()) or digest(path) != release["files"][name]:
        raise ValueError(f"release member differs from frozen content: {name}")
    return path


def measured_shapes(release, task):
    contract = release["contracts"][task]
    if "shape_comparisons" not in contract:
        return None
    path = checked_member(release, contract["shape_comparisons"])
    return json.loads(path.read_bytes())["tasks"][task]


def _f32(task, backend, path, values):
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    x = values[0]
    if task == "op01_f32_weekly_v2":
        fn = lib.rocprim_add_relu
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_size_t, ptr]
        def run():
            out = torch.empty_like(x)
            status = fn(x.data_ptr(), values[1].data_ptr(), out.data_ptr(), x.numel(),
                        torch.cuda.current_stream(x.device).cuda_stream)
            if status:
                raise RuntimeError(f"rocPRIM Add+ReLU returned {status}")
            return out
    else:
        fn = lib.reduce_rows
        fn.argtypes = [ctypes.c_int]*3 + [ptr]*4
        if backend != "candidate" or tuple(x.shape) != (4, 16384):
            raise ValueError("single-block ReduceSum requires the registered target")
        def run():
            out = x.new_empty((4, 1))
            status = fn(1, 4, 16384, x.data_ptr(), out.data_ptr(), None,
                        torch.cuda.current_stream(x.device).cuda_stream)
            if status:
                raise RuntimeError(f"HIP ReduceSum returned {status}")
            return out
    fn.restype = ctypes.c_int
    return run


def prepare(task, *inputs):
    """Bind an inference call to fixed input buffers. In-place value updates are visible.

    Call the returned function without arguments. Prepare again for different buffers.
    Setup verifies the release, shape, physical device, dtype and layout once.
    """
    release = json.loads(MANIFEST.read_bytes())
    entry = measured_shapes(release, task)
    if entry is None:
        raise ValueError(f"no prepared-call catalog for {task}")
    ref = importlib.import_module(f"tasks.{task}.reference")
    if digest(Path(ref.__file__)) != entry["oracle"]:
        raise ValueError("task reference differs from the measured release")
    ref.validate_inputs(*inputs)
    if any(x.requires_grad for x in inputs):
        raise ValueError("prepared release calls require inference inputs")
    values = tuple(x.detach() for x in inputs)
    fallback = functools.partial(ref.reference, *values)
    x = values[0]
    if x.device.type != "cuda" or torch.cuda.device_count() != 1:
        return fallback
    if verify_assigned_device()["pci_bus_id"] != entry["pci"] or not all(v.is_contiguous() for v in values):
        return fallback
    if entry["axes"] == ["M","N","K"]:
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction or torch.backends.cuda.matmul.allow_tf32:
            return fallback
        dims = (x.shape[0],values[1].shape[1],x.shape[1])
    else:
        dims = x.shape
    row = entry["rows"].get("x".join(map(str,dims)))
    if row is None or row["backend"] == "reference":
        return fallback
    backend = row["backend"]
    if backend in ("torch_mm", "half_projection"):
        def matrix_call():
            if (torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32
                    or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
                with torch.autocast(device_type="cuda", enabled=False):
                    return fallback()
            product = torch.mm(values[0], values[1])
            if backend == "half_projection":
                return torch.nn.functional.silu(product + values[2])
            return product
        return matrix_call
    if backend == "torch_sum":
        return functools.partial(torch.sum,x,dim=-1,keepdim=True,dtype=torch.float32)
    path = checked_member(release, row["artifact"])
    if path.suffix == ".so":
        return _f32(task, backend, path, values)
    case = json.loads(path.read_bytes())["cases"][row["key"]]
    if any(list(v.shape)!=s or str(v.dtype)!="torch."+dtype for v,(s,dtype) in zip(values,case["io"][:-1],strict=True)):
        raise ValueError("input tensors differ from the compiled launch")
    launch = prepare_launch(LaunchGraph(case["graph"],case["io"]))
    shape, dtype = case["io"][-1]
    def run():
        out = torch.empty(shape,device=x.device,dtype=getattr(torch,dtype))
        launch(*values,out)
        return out
    return run

