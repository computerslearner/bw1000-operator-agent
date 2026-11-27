"""Independent reference for RMSNorm-FP16."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask('rmsnorm_v1', 'RMSNorm-FP16', ('x', 'gamma'), ('M', 'N'), ("D03", "D07"),
                  0.0005, 0.002, spec_version="thesis-dev-v1", numeric_profile="FP16-dev-v1",
                  input_dtype="float16", output_dtype="float16",
                  precision_description="float16 inputs and output with float32 intermediate arithmetic")


def validate_inputs(x, gamma):
    inputs = (x, gamma,)
    if any(x.dtype != torch.float16 or not x.numel() or not x.is_contiguous()
           or x.device != inputs[0].device or not bool(torch.isfinite(x).all()) for x in inputs):
        raise ValueError("expected finite contiguous FP16 inputs on one device")
    if x.ndim != 2 or gamma.shape != (x.shape[1],):
        raise ValueError("expected X[M,N] with matching affine vectors")


def reference(x, gamma):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()).half()


def make_inputs(row):
    m, n = row["M"], row["N"]
    shapes = ((m, n), (n,), )
    if row["pattern"] == "uniform":
        generator = torch.Generator().manual_seed(row["seed"])
        return tuple((torch.rand(shape, generator=generator) * 2 - 1).half() for shape in shapes)
    values = tuple(torch.zeros(shape, dtype=torch.float16) for shape in shapes)
    if row["pattern"] == "tail_probe":
        values[0][:, -1] = 0.75
        values[1].fill_(1)
    elif row["pattern"] != "zeros":
        raise ValueError("unknown development pattern")
    return values
