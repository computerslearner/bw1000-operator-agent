"""Level 2. Residual addition followed by affine LayerNorm, one output."""
import torch
from runner.weekly import WeeklyTask


TASK = WeeklyTask(
    "fused_residual_layernorm_fp16_public", "Residual-LayerNorm-FP16-public",
    ("x", "residual", "gamma", "beta"), ("M", "N"), (), 0.0005, 0.002,
    spec_version="forge-public-v1", numeric_profile="Residual-LayerNorm-FP16-public",
    input_dtype="float16", output_dtype="float16",
    precision_description="For X and residual [M,N], round X + residual to FP16 first. "
    "Normalize each row of this sum in FP32 using population variance and epsilon 1e-5. "
    "Multiply by gamma[N] and add beta[N] in FP32, then round the only output [M,N] to FP16. "
    "All inputs are contiguous FP16 in [-2,2].")
tensor_layout = dict(input_axes=[["M","N"], ["M","N"], ["N"], ["N"]],
                     output_axes=["M","N"], reduction_axes=["N"], contiguous=True)
public_shapes = [(8,128), (16,512), (64,768), (128,1024), (128,1031), (256,2048),
                 (512,2048), (512,4096), (1024,4099), (1024,8192)]


def validate_inputs(x, residual, gamma, beta):
    if (x.ndim != 2 or x.shape != residual.shape or gamma.shape != (x.shape[1],)
            or beta.shape != gamma.shape):
        raise ValueError("expected two matrices and two affine vectors")
    if any(t.dtype != torch.float16 or t.device != x.device or not t.is_contiguous()
           or not t.numel() or not bool((t.abs() <= 2).all()) for t in (x, residual, gamma, beta)):
        raise ValueError("expected contiguous FP16 inputs in [-2,2] on one device")


def reference(x, residual, gamma, beta):
    u = (x.float() + residual.float()).half().float()
    return torch.nn.functional.layer_norm(u, (u.shape[-1],), gamma.float(), beta.float(), 1e-5).half()


def make_inputs(case):
    m, n = case["M"], case["N"]
    shapes = ((m,n), (m,n), (n,), (n,))
    if case["pattern"] == "uniform":
        rng = torch.Generator().manual_seed(case["seed"])
        return tuple(torch.empty(d).uniform_(-2, 2, generator=rng).half() for d in shapes)
    x, residual, gamma, beta = (torch.zeros(d, dtype=torch.float16) for d in shapes)
    if case["pattern"] == "tail_probe":
        x.fill_(1)
        residual[:, -1] = 0.03125
        gamma.fill_(1)
        beta[-1] = -0.25
    elif case["pattern"] != "zeros":
        raise ValueError("unknown input pattern")
    return x, residual, gamma, beta


def safe_baseline(symbol):
    from optimization.hip_multishape import HIPLaunchSpec
    body = """
    const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= HIP_DIM_M) return;
    const size_t base = row * HIP_DIM_N;
    auto value = [&](int j) {
        float sum = hlk_f16_to_f32(x[base+j]) + hlk_f16_to_f32(residual[base+j]);
        return hlk_f16_to_f32(hlk_f32_to_f16_rn(sum));
    };
    float mean = 0.f, carry = 0.f;
    for (int j = 0; j < HIP_DIM_N; ++j) {
        const float term = value(j) - carry;
        const float total = mean + term;
        carry = (total - mean) - term;
        mean = total;
    }
    mean /= HIP_DIM_N;
    float var = 0.f;
    carry = 0.f;
    for (int j = 0; j < HIP_DIM_N; ++j) {
        const float v = value(j) - mean;
        const float term = v*v - carry;
        const float total = var + term;
        carry = (total - var) - term;
        var = total;
    }
    const float inv = rsqrtf(var / HIP_DIM_N + 1.e-5f);
    for (int j = 0; j < HIP_DIM_N; ++j) {
        const float z = (value(j) - mean)*inv;
        output[base+j] = hlk_f32_to_f16_rn(z * hlk_f16_to_f32(gamma[j]) + hlk_f16_to_f32(beta[j]));
    }
"""
    return ('extern "C" __global__ void ' + symbol +
            '(const __half* __restrict__ x, const __half* __restrict__ residual, '
            'const __half* __restrict__ gamma, const __half* __restrict__ beta, '
            '__half* __restrict__ output) {' + body + '}',
            HIPLaunchSpec(symbol, (64,1,1), ("ceildiv(HIP_DIM_M,64)",1,1)))
