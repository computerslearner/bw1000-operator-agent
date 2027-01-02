"""Public rowwise extension, including a deliberately simple independent fallback."""
import torch
from runner.weekly import WeeklyTask

TASK = WeeklyTask("logsoftmax_fp16_public", "LogSoftmax-FP16-public", ("x",), ("M","N"), (), 0.001, 0.002,
                  spec_version="forge-public-v1", numeric_profile="LogSoftmax-FP16-public",
                  input_dtype="float16", output_dtype="float16",
                  precision_description="Rowwise log_softmax over the last axis N. Compute x - logsumexp(x) "
                                        "in FP32 using a stable maximum shift. Finite FP16 inputs in [-8,8], "
                                        "round once to FP16.")
tensor_layout = dict(input_axes=[["M","N"]], output_axes=["M","N"], reduction_axes=["N"], contiguous=True)
public_shapes = [(8,128), (16,512), (64,768), (128,1024), (128,1031), (256,2048),
                 (512,2048), (512,4096), (1024,4099), (1024,8192)]


def validate_inputs(x):
    if (x.ndim != 2 or x.dtype != torch.float16 or not x.is_contiguous() or not x.numel()
            or not bool((x.abs() <= 8).all())):
        raise ValueError("expected finite FP16 matrix in [-8,8]")


def reference(x):
    return torch.log_softmax(x.float(), dim=-1).half()


def make_inputs(case):
    dims = (case["M"], case["N"])
    if case["pattern"] == "uniform":
        rng = torch.Generator().manual_seed(case["seed"])
        return (torch.empty(dims).uniform_(-8, 8, generator=rng).half(),)
    x = torch.zeros(dims,dtype=torch.float16)
    if case["pattern"] == "tail_probe":
        x[:,-1] = 4
    elif case["pattern"] != "zeros":
        raise ValueError("unknown input pattern")
    return (x,)


def safe_baseline(symbol):
    from optimization.hip_multishape import HIPLaunchSpec
    body = """
    const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= HIP_DIM_M) return;
    const size_t base = row * HIP_DIM_N;
    float peak = hlk_f16_to_f32(x[base]);
    for (int j = 1; j < HIP_DIM_N; ++j)
        peak = fmaxf(peak, hlk_f16_to_f32(x[base+j]));
    float sum = 0.f, carry = 0.f;
    for (int j = 0; j < HIP_DIM_N; ++j) {
        const float y = expf(hlk_f16_to_f32(x[base+j]) - peak) - carry;
        const float total = sum + y;
        carry = (total - sum) - y;
        sum = total;
    }
    const float norm = logf(sum);
    for (int j = 0; j < HIP_DIM_N; ++j)
        output[base+j] = hlk_f32_to_f16_rn((hlk_f16_to_f32(x[base+j]) - peak) - norm);
"""
    return ('extern "C" __global__ void ' + symbol +
            '(const __half* __restrict__ x, __half* __restrict__ output) {' + body + '}',
            HIPLaunchSpec(symbol, (64,1,1), ("ceildiv(HIP_DIM_M,64)",1,1)))
