"""Independent FP16-input, FP32-output row reduction reference."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask("reduce_sum_v1", "ReduceSum-FP16", ("x",), ("M", "N"), ("D03", "D08"),
                  1e-5, 1e-6, row_output=True, spec_version="thesis-dev-v1", numeric_profile="FP16-dev-v1",
                  input_dtype="float16", precision_description="float16 input; float32 accumulation and output")


def validate_inputs(x):
    if x.ndim != 2 or not x.numel() or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError("expected a nonempty contiguous float16 matrix")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("expected finite input")


def reference(x):
    return torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)


def make_inputs(case):
    shape = case["M"], case["N"]
    if case["pattern"] == "uniform":
        generator = torch.Generator().manual_seed(case["seed"])
        return ((torch.rand(shape, generator=generator) * 2 - 1).half(),)
    x = torch.zeros(shape, dtype=torch.float16)
    if case["pattern"] == "tail_probe":
        x[:, -1] = 0.75
    elif case["pattern"] != "zeros":
        raise ValueError("unknown development pattern")
    return (x,)
