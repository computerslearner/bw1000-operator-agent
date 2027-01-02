"""Public extension contract. No tuning catalog or prior candidate."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask("gelu_fp16_public", "GELU-FP16-public", ("x",), ("N",), (), 0.001, 0.002,
                  spec_version="forge-public-v1", numeric_profile="GELU-FP16-public",
                  input_dtype="float16", output_dtype="float16",
                  precision_description="GELU(x) = x * 0.5 * (1 + erf(x/sqrt(2))). Finite FP16 inputs "
                                        "in [-8,8], FP32 calculation, round once to FP16.")
tensor_layout = dict(input_axes=[["N"]], output_axes=["N"], reduction_axes=[], contiguous=True)
public_shapes = [(1536,), (8192,), (49152,), (131072,), (262151,), (524288,),
                 (1048576,), (2097152,), (4194307,), (8388608,)]


def validate_inputs(x):
    if (x.ndim != 1 or x.dtype != torch.float16 or not x.is_contiguous() or not x.numel()
            or not bool((x.abs() <= 8).all())):
        raise ValueError("expected finite FP16 vector in [-8,8]")


def reference(x):
    return torch.nn.functional.gelu(x.float(), approximate="none").half()


def make_inputs(case):
    return (public_input(case, (case["N"],)),)


def public_input(case, shape):
    if case["pattern"] == "uniform":
        rng = torch.Generator().manual_seed(case["seed"])
        return torch.empty(shape).uniform_(-8, 8, generator=rng).half()
    x = torch.zeros(shape, dtype=torch.float16)
    if case["pattern"] == "tail_probe":
        x.view(-1)[-1] = 4
    elif case["pattern"] != "zeros":
        raise ValueError("unknown input pattern")
    return x


def safe_baseline(symbol):
    from optimization.hip_multishape import HIPLaunchSpec
    body = """
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HIP_NUMEL) {
        const float a = hlk_f16_to_f32(x[i]);
        output[i] = hlk_f32_to_f16_rn(0.5f * a * (1.f + erff(a * 0.7071067811865475f)));
    }
"""
    return ('extern "C" __global__ void ' + symbol +
            '(const __half* __restrict__ x, __half* __restrict__ output) {' + body + '}',
            HIPLaunchSpec(symbol, (256,1,1), ("ceildiv(HIP_NUMEL,256)",1,1)))
