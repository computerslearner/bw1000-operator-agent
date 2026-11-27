"""Independent reference for MatMulBiasSiLU-FP16."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask('matmul_bias_silu_v1', 'MatMulBiasSiLU-FP16', ('a', 'b', 'bias'), ('M', 'N', 'K'), ("D03", "D07"),
                  0.001, 0.002, spec_version="thesis-dev-v1", numeric_profile="FP16-dev-v1",
                  input_dtype="float16", output_dtype="float16",
                  precision_description="float16 inputs and output with float32 intermediate arithmetic")


def validate_inputs(a, b, bias):
    inputs = (a, b, bias,)
    if any(x.dtype != torch.float16 or not x.numel() or not x.is_contiguous()
           or x.device != inputs[0].device or not bool(torch.isfinite(x).all()) for x in inputs):
        raise ValueError("expected finite contiguous FP16 inputs on one device")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or bias.shape != (b.shape[1],):
        raise ValueError("expected A[M,K] and B[K,N]")


def reference(a, b, bias):
    c = (a.float() @ b.float()).half()
    d = (c.float() + bias.float()).half()
    return torch.nn.functional.silu(d.float()).half()


def make_inputs(row):
    m, n = row["M"], row["N"]
    shapes = ((m, row["K"]), (row["K"], n), (n,))
    if row["pattern"] == "uniform":
        generator = torch.Generator().manual_seed(row["seed"])
        return tuple((torch.rand(shape, generator=generator) * 2 - 1).half() for shape in shapes)
    values = tuple(torch.zeros(shape, dtype=torch.float16) for shape in shapes)
    if row["pattern"] == "tail_probe":
        values[0][:, -1], values[1][-1, :] = 0.5, 0.5
    elif row["pattern"] != "zeros":
        raise ValueError("unknown development pattern")
    return values


def output_shape(inputs):
    return inputs[0].shape[0], inputs[1].shape[1]
