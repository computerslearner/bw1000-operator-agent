"""Development SiLU contract and deterministic extension inputs."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask(
    "silu_fp16_dev_v1", "SiLU-FP16-extension", ("x",), ("N",), ("E01", "E02"),
    0.001, 0.002, spec_version="extension-dev-v1", numeric_profile="SiLU-FP16-dev-v1",
    input_dtype="float16", output_dtype="float16",
    precision_description="finite FP16 vector in [-16,16]; FP32 x*sigmoid(x); FP16 output",
)


def validate_inputs(x):
    if x.ndim != 1 or not x.numel() or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError("expected a nonempty contiguous FP16 vector")
    if not bool(torch.isfinite(x).all()) or bool((x.abs() > 16).any()):
        raise ValueError("SiLU extension input must be finite and within [-16,16]")


def reference(x):
    value = x.float()
    return (value * torch.sigmoid(value)).half()


def make_inputs(case):
    n = case["N"]
    if case["pattern"] == "uniform":
        generator = torch.Generator().manual_seed(case["seed"])
        return ((torch.rand(n, generator=generator) * 32 - 16).half(),)
    value = torch.zeros(n, dtype=torch.float16)
    if case["pattern"] == "tail_probe":
        value[-1] = 3.0
    elif case["pattern"] == "extremes":
        probes = torch.tensor([-16.,-8.,-1.,-0.001,0.,0.001,1.,8.,16.], dtype=value.dtype)
        value[:] = probes[torch.arange(n) % probes.numel()]
    elif case["pattern"] != "zeros":
        raise ValueError("unknown SiLU extension input pattern")
    return (value,)
