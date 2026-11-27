"""Independent FP16 Add+ReLU reference and development inputs."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask("add_relu_fp16_v1", "AddReLU-FP16", ("a", "b"), ("N",), ("D02", "D07"),
                  0., 0., spec_version="thesis-dev-v1", numeric_profile="FP16-dev-v1",
                  input_dtype="float16", output_dtype="float16",
                  precision_description="float16 inputs; float16 rounding before ReLU; float16 output")


def validate_inputs(a, b):
    if a.ndim != 1 or not a.numel() or a.shape != b.shape or a.device != b.device:
        raise ValueError("expected two vectors with identical nonempty shape and device")
    if any(x.dtype != torch.float16 or not x.is_contiguous()
           or not bool(torch.isfinite(x).all()) for x in (a, b)):
        raise ValueError("expected finite contiguous float16 inputs")


def reference(a, b):
    return torch.relu((a.float() + b.float()).half())


def make_inputs(case):
    n, pattern = case["N"], case["pattern"]
    if pattern == "uniform":
        generator = torch.Generator().manual_seed(case["seed"])
        return tuple((torch.rand(n, generator=generator) * 2 - 1).half() for _ in range(2))
    a, b = (torch.zeros(n, dtype=torch.float16) for _ in range(2))
    if pattern == "tail_probe":
        a[-1], b[-1] = 0.25, 0.5
    elif pattern != "zeros":
        raise ValueError("unknown development pattern")
    return a, b
