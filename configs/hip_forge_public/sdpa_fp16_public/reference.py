"""Level 3. Dense single-head self-attention with independent Q, K and V."""
import torch
from runner.weekly import WeeklyTask


TASK = WeeklyTask(
    "sdpa_fp16_public", "SDPA-FP16-public", ("q", "k", "v"), ("B", "S", "D"), (), 0.0005, 0.002,
    spec_version="forge-public-v1", numeric_profile="SDPA-FP16-public",
    input_dtype="float16", output_dtype="float16",
    precision_description="Independent contiguous FP16 Q,K,V [B,S,D] in [-2,2]. For each batch "
    "compute softmax(Q @ transpose(K) / sqrt(D), dim=-1) @ V in FP32 with a stable row maximum. "
    "No mask, causal restriction or dropout. Round only the final output [B,S,D] to FP16.")
tensor_layout = dict(input_axes=[["B","S","D"] for _ in range(3)],
                     output_axes=["B","S","D"], reduction_axes=["D","S"], contiguous=True)
public_shapes = [(1,16,32), (2,32,64), (1,63,64), (4,64,64), (2,128,80),
                 (1,192,96), (4,256,64), (2,384,128), (1,511,64), (2,512,128)]


def validate_inputs(q, k, v):
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("expected matching [B,S,D] tensors")
    if any(t.dtype != torch.float16 or t.device != q.device or not t.is_contiguous()
           or not t.numel() or not bool((t.abs() <= 2).all()) for t in (q,k,v)):
        raise ValueError("expected contiguous FP16 inputs in [-2,2] on one device")


def reference(q, k, v):
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    return torch.matmul(torch.softmax(scores, dim=-1), v.float()).half()


def make_inputs(case):
    dims = (case["B"], case["S"], case["D"])
    if case["pattern"] == "uniform":
        rng = torch.Generator().manual_seed(case["seed"])
        return tuple(torch.empty(dims).uniform_(-2, 2, generator=rng).half() for _ in range(3))
    q, k, v = (torch.zeros(dims, dtype=torch.float16) for _ in range(3))
    if case["pattern"] == "tail_probe":
        q[:, -1, :] = 1
        k[:, -1, :] = 1
        v[:, -1, -1] = 2
    elif case["pattern"] != "zeros":
        raise ValueError("unknown input pattern")
    return q, k, v


def safe_baseline(symbol):
    from optimization.hip_multishape import HIPLaunchSpec
    body = """
    __shared__ float weights[HIP_DIM_S];
    const size_t row = (size_t)blockIdx.x;
    const size_t batch = (row / HIP_DIM_S) * HIP_DIM_S * HIP_DIM_D;
    const size_t base = row * HIP_DIM_D;
    for (int j = threadIdx.x; j < HIP_DIM_S; j += blockDim.x) {
        float dot = 0.f;
        const size_t key = batch + (size_t)j * HIP_DIM_D;
        for (int d = 0; d < HIP_DIM_D; ++d)
            dot += hlk_f16_to_f32(q[base+d]) * hlk_f16_to_f32(k[key+d]);
        weights[j] = dot * rsqrtf((float)HIP_DIM_D);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float peak = weights[0];
        for (int j = 1; j < HIP_DIM_S; ++j) peak = fmaxf(peak, weights[j]);
        float sum = 0.f;
        for (int j = 0; j < HIP_DIM_S; ++j) {
            weights[j] = expf(weights[j] - peak);
            sum += weights[j];
        }
        for (int j = 0; j < HIP_DIM_S; ++j) weights[j] /= sum;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HIP_DIM_D; d += blockDim.x) {
        float z = 0.f;
        for (int j = 0; j < HIP_DIM_S; ++j)
            z += weights[j] * hlk_f16_to_f32(v[batch + (size_t)j * HIP_DIM_D + d]);
        output[base+d] = hlk_f32_to_f16_rn(z);
    }
"""
    return ('extern "C" __global__ void ' + symbol +
            '(const __half* __restrict__ q, const __half* __restrict__ k, '
            'const __half* __restrict__ v, __half* __restrict__ output) {' + body + '}',
            HIPLaunchSpec(symbol, (64,1,1), ("HIP_DIM_B * HIP_DIM_S",1,1)))
