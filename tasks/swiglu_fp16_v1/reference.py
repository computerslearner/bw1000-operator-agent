"""Reference and public development inputs for the gated FFN activation."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask("swiglu_fp16_v1", "SwiGLU-FP16", ("gate", "up"), ("T", "I"),
                  ("G01", "G03"), 0.0005, 0.001, spec_version="extension-dev-v1",
                  numeric_profile="SwiGLU-FP16-v1", input_dtype="float16", output_dtype="float16",
                  precision_description="FP32 SiLU(gate) times FP32 up; cast once to FP16")


def validate_inputs(gate, up):
    if gate.ndim != 2 or not gate.numel() or up.shape != gate.shape or up.device != gate.device:
        raise ValueError("expected nonempty equal [T,I] matrices on the same device")
    for tensor in (gate, up):
        if tensor.dtype != torch.float16 or not tensor.is_contiguous():
            raise ValueError("expected contiguous FP16 inputs")
        if not bool(torch.isfinite(tensor).all()) or bool((tensor.abs() > 8).any()):
            raise ValueError("SwiGLU input outside finite [-8,8]")


def reference(gate, up):
    return (torch.nn.functional.silu(gate.float()) * up.float()).half()


def make_inputs(case):
    shape = (case["T"], case["I"])
    pattern = case["pattern"]
    if pattern == "uniform":
        generator = torch.Generator().manual_seed(case["seed"])
        return tuple((torch.rand(shape, generator=generator) * 16 - 8).half() for _ in range(2))
    gate, up = (torch.zeros(shape, dtype=torch.float16) for _ in range(2))
    if pattern == "tail_probe":
        gate[:, -1], up[:, -1] = -2., 3.
    elif pattern == "extremes":
        values = torch.tensor([-8., -1., -0.25, 0., 0.5, 2., 8.], dtype=gate.dtype)
        index = torch.arange(gate.numel()).reshape(shape)
        gate.copy_(values[index % len(values)])
        up.copy_(values[(index + 2) % len(values)])
    elif pattern != "zeros":
        raise ValueError("unknown SwiGLU input pattern")
    return gate, up
