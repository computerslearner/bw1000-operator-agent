"""Q02 general-purpose HIP safety baselines B, adapted from 4fb7e50.

No historical winner, model prompt or G0 dependency. Gate 0 alone does not
establish correctness. Only the separate device procedure may verify a bundle.
"""
from __future__ import annotations

import re
from typing import Callable

from optimization.hip_multishape import ABIContract, HIPLaunchSpec, HIPRegimeVariant, MultiShapePortfolio
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_v7_preflight import preflight_hip_variant_v7
from optimization.shape_registry import PUBLIC_SHAPE_SPEC_VERSION, SHAPE_SPEC_VERSION, load_shape_spec, task_shapes


SPEC = "configs/thesis_dev_v2_shapes.json"


def _add_relu_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ output
) {{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)HIP_NUMEL) {{
        const float sum_f = hlk_f16_to_f32(a[i]) + hlk_f16_to_f32(b[i]);
        const float rounded = hlk_f16_to_f32(hlk_f32_to_f16_rn(sum_f));
        output[i] = hlk_f32_to_f16_rn(rounded > 0.0f ? rounded : 0.0f);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("ceildiv(HIP_NUMEL, 256)", "1", "1"))


def _silu_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    __half* __restrict__ output
) {{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)HIP_NUMEL) {{
        const float v = hlk_f16_to_f32(x[i]);
        const float y = v / (1.0f + expf(-v));
        output[i] = hlk_f32_to_f16_rn(y);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("ceildiv(HIP_NUMEL, 256)", "1", "1"))


def _swiglu_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ output
) {{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)HIP_NUMEL) {{
        const float g = hlk_f16_to_f32(gate[i]);
        const float u = hlk_f16_to_f32(up[i]);
        const float s = g / (1.0f + expf(-g));
        output[i] = hlk_f32_to_f16_rn(s * u);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("ceildiv(HIP_NUMEL, 256)", "1", "1"))


def _reduce_sum_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    # Preserve the FP32 contract. Carry the TwoSum residual through both
    # levels, including the final tree where cancellation may be largest.
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    float* __restrict__ output
) {{
    const size_t row = (size_t)blockIdx.x;
    const size_t rows = (size_t)HIP_DIM_0;
    const size_t cols = (size_t)HIP_DIM_1;
    if (row >= rows) return;
    __shared__ float smem[256];
    __shared__ float errors[256];
    float acc = 0.0f;
    float error = 0.0f;
    const size_t base = row * cols;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float value = hlk_f16_to_f32(x[base + c]);
        const float sum = acc + value;
        const float part = sum - acc;
        error += (acc - (sum - part)) + (value - part);
        acc = sum;
    }}
    smem[threadIdx.x] = acc;
    errors[threadIdx.x] = error;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            const float left = smem[threadIdx.x];
            const float right = smem[threadIdx.x + stride];
            const float sum = left + right;
            const float part = sum - left;
            const float residual = (left - (sum - part)) + (right - part);
            errors[threadIdx.x] += errors[threadIdx.x + stride] + residual;
            smem[threadIdx.x] = sum;
        }}
        __syncthreads();
    }}
    if (threadIdx.x == 0) {{
        output[row] = smem[0] + errors[0];
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("HIP_DIM_0", "1", "1"))


def _softmax_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    __half* __restrict__ output
) {{
    const size_t row = (size_t)blockIdx.x;
    const size_t rows = (size_t)HIP_DIM_0;
    const size_t cols = (size_t)HIP_DIM_1;
    if (row >= rows) return;
    __shared__ float smem[256];
    const size_t base = row * cols;
    float local_max = -INFINITY;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float v = hlk_f16_to_f32(x[base + c]);
        if (v > local_max) local_max = v;
    }}
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride && smem[threadIdx.x + stride] > smem[threadIdx.x]) {{
            smem[threadIdx.x] = smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float row_max = smem[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        local_sum += expf(hlk_f16_to_f32(x[base + c]) - row_max);
    }}
    smem[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float inv_sum = 1.0f / smem[0];
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float e = expf(hlk_f16_to_f32(x[base + c]) - row_max);
        output[base + c] = hlk_f32_to_f16_rn(e * inv_sum);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("HIP_DIM_0", "1", "1"))


def _rmsnorm_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    __half* __restrict__ output
) {{
    const size_t row = (size_t)blockIdx.x;
    const size_t rows = (size_t)HIP_DIM_0;
    const size_t cols = (size_t)HIP_DIM_1;
    if (row >= rows) return;
    __shared__ float smem[256];
    const size_t base = row * cols;
    float acc = 0.0f;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float v = hlk_f16_to_f32(x[base + c]);
        acc += v * v;
    }}
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float inv_rms = rsqrtf(smem[0] / (float)cols + 1e-5f);
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float v = hlk_f16_to_f32(x[base + c]);
        const float g = hlk_f16_to_f32(gamma[c]);
        output[base + c] = hlk_f32_to_f16_rn(v * inv_rms * g);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("HIP_DIM_0", "1", "1"))


def _layernorm_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    __half* __restrict__ output
) {{
    const size_t row = (size_t)blockIdx.x;
    const size_t rows = (size_t)HIP_DIM_0;
    const size_t cols = (size_t)HIP_DIM_1;
    if (row >= rows) return;
    __shared__ float smem[256];
    const size_t base = row * cols;
    float sum = 0.0f;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        sum += hlk_f16_to_f32(x[base + c]);
    }}
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float mean = smem[0] / (float)cols;
    __syncthreads();
    float var_sum = 0.0f;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float d = hlk_f16_to_f32(x[base + c]) - mean;
        var_sum += d * d;
    }}
    smem[threadIdx.x] = var_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float inv_std = rsqrtf(smem[0] / (float)cols + 1e-5f);
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const float norm = (hlk_f16_to_f32(x[base + c]) - mean) * inv_std;
        const float g = hlk_f16_to_f32(gamma[c]);
        const float b = hlk_f16_to_f32(beta[c]);
        output[base + c] = hlk_f32_to_f16_rn(norm * g + b);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("HIP_DIM_0", "1", "1"))


def _residual_rmsnorm_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ x,
    const __half* __restrict__ residual,
    const __half* __restrict__ gamma,
    __half* __restrict__ output
) {{
    const size_t row = (size_t)blockIdx.x;
    const size_t rows = (size_t)HIP_DIM_0;
    const size_t cols = (size_t)HIP_DIM_1;
    if (row >= rows) return;
    __shared__ float smem[256];
    const size_t base = row * cols;
    float acc = 0.0f;
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const __half u_h = hlk_f32_to_f16_rn(hlk_f16_to_f32(x[base + c]) + hlk_f16_to_f32(residual[base + c]));
        const float u = hlk_f16_to_f32(u_h);
        acc += u * u;
    }}
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (threadIdx.x < stride) {{
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }}
        __syncthreads();
    }}
    const float inv_rms = rsqrtf(smem[0] / (float)cols + 1e-5f);
    for (size_t c = (size_t)threadIdx.x; c < cols; c += (size_t)blockDim.x) {{
        const __half u_h = hlk_f32_to_f16_rn(hlk_f16_to_f32(x[base + c]) + hlk_f16_to_f32(residual[base + c]));
        const float u = hlk_f16_to_f32(u_h);
        const float g = hlk_f16_to_f32(gamma[c]);
        output[base + c] = hlk_f32_to_f16_rn(u * inv_rms * g);
    }}
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("HIP_DIM_0", "1", "1"))


def _matmul_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ output
) {{
    const int tid = (int)threadIdx.x;
    const size_t row = (size_t)blockIdx.y * 16 + (size_t)(tid >> 4);
    const size_t col = (size_t)blockIdx.x * 16 + (size_t)(tid & 15);
    const size_t rows = (size_t)HIP_DIM_M;
    const size_t cols = (size_t)HIP_DIM_N;
    const size_t depth = (size_t)HIP_DIM_K;
    if (row >= rows || col >= cols) return;
    float acc = 0.0f;
    for (size_t k = 0; k < depth; ++k) {{
        acc += hlk_f16_to_f32(a[row * depth + k]) * hlk_f16_to_f32(b[k * cols + col]);
    }}
    output[row * cols + col] = hlk_f32_to_f16_rn(acc);
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("ceildiv(HIP_DIM_N, 16)", "ceildiv(HIP_DIM_M, 16)", "1"))


def _matmul_bias_silu_src(symbol: str) -> tuple[str, HIPLaunchSpec]:
    src = f"""
extern "C" __global__ void {symbol}(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ bias,
    __half* __restrict__ output
) {{
    const int tid = (int)threadIdx.x;
    const size_t row = (size_t)blockIdx.y * 16 + (size_t)(tid >> 4);
    const size_t col = (size_t)blockIdx.x * 16 + (size_t)(tid & 15);
    const size_t rows = (size_t)HIP_DIM_M;
    const size_t cols = (size_t)HIP_DIM_N;
    const size_t depth = (size_t)HIP_DIM_K;
    if (row >= rows || col >= cols) return;
    float acc = 0.0f;
    for (size_t k = 0; k < depth; ++k) {{
        acc += hlk_f16_to_f32(a[row * depth + k]) * hlk_f16_to_f32(b[k * cols + col]);
    }}
    const __half c_h = hlk_f32_to_f16_rn(acc);
    const __half d_h = hlk_f32_to_f16_rn(hlk_f16_to_f32(c_h) + hlk_f16_to_f32(bias[col]));
    const float d_f = hlk_f16_to_f32(d_h);
    const float y = d_f / (1.0f + expf(-d_f));
    output[row * cols + col] = hlk_f32_to_f16_rn(y);
}}
""".strip()
    return src, HIPLaunchSpec(symbol, (256, 1, 1), ("ceildiv(HIP_DIM_N, 16)", "ceildiv(HIP_DIM_M, 16)", "1"))


SAFE_BASELINE_BUILDERS: dict[str, Callable[[str], tuple[str, HIPLaunchSpec]]] = {
    "add_relu_fp16_v1": _add_relu_src,
    "silu_fp16_dev_v1": _silu_src,
    "swiglu_fp16_v1": _swiglu_src,
    "reduce_sum_v1": _reduce_sum_src,
    "softmax_v1": _softmax_src,
    "rmsnorm_v1": _rmsnorm_src,
    "layernorm_compat_v1": _layernorm_src,
    "residual_rmsnorm_v1": _residual_rmsnorm_src,
    "matmul_v1": _matmul_src,
    "matmul_bias_silu_v1": _matmul_bias_silu_src,
}


def build_safe_baseline_variant(
    task_key: str,
    abi: ABIContract,
    *,
    symbol: str | None = None,
) -> tuple[HIPRegimeVariant, str]:
    """Return an unoptimized, contract-clean HIP fallback variant and its source label."""
    builder = SAFE_BASELINE_BUILDERS.get(task_key)
    if builder is None and load_shape_spec()["spec_version"] == PUBLIC_SHAPE_SPEC_VERSION:
        from runner.task_registry import get_task_adapter
        builder = getattr(get_task_adapter(task_key).task.reference, "safe_baseline", None)
    if builder is None:
        raise KeyError(f"no naive safe baseline registered for {task_key!r}")
    if abi != build_task_abi_contract(task_key, shape_spec=SPEC):
        raise ValueError("safety baseline requires the current registered ABI and task hash")
    if symbol is not None and not re.fullmatch(r"[A-Za-z_]\w{0,127}", symbol, re.ASCII):
        raise ValueError("invalid kernel symbol")
    sym = symbol or f"{task_key}_safe_baseline_hip"
    src, launch = builder(sym)
    # Gate 0 checks pointer arity and constness. Also check exact types and order.
    signature = " ".join(src.split("{", 1)[0].split())
    if signature.replace("( ", "(").replace(" )", ")") != abi.expected_signature(sym):
        raise ValueError(f"{task_key}: safety source signature does not match ABI")
    source_id = f"safe_baseline:{task_key}"
    variant = HIPRegimeVariant(
        regime_id="__default__",
        hip_source=src,
        launch_spec=launch,
        primitive_id=source_id,
        parent_regime_source="safe_baseline",
        round_index=0,
    )
    return variant, source_id


def tail_dims(abi: ABIContract) -> tuple[int, ...]:
    """Extra public correctness probe, outside the registered timing set."""
    return {("N",): (257,), ("M", "N"): (3, 259), ("T", "I"): (3, 259),
            ("M", "N", "K"): (17, 19, 23), ("B", "S", "D"): (2, 17, 33)}[abi.axes]


def build_safe_portfolio(task_key: str) -> MultiShapePortfolio:
    """Build B with a single shape-parametric path. Never initialize a C0 or G0."""
    abi = build_task_abi_contract(task_key, shape_spec=SPEC)
    variant, source_id = build_safe_baseline_variant(task_key, abi)
    spec = load_shape_spec()
    rows = task_shapes(task_key, spec=spec)
    if spec["spec_version"] not in (SHAPE_SPEC_VERSION, PUBLIC_SHAPE_SPEC_VERSION) or any(
        tuple(row["axes"]) != abi.axes or row["dtype"] != abi.args[0].dtype
        or row["layout"] != ("row_major" if "K" in abi.axes else "contiguous")
        for row in rows
    ):
        raise ValueError(f"{task_key}: unsupported shape contract")
    gate = preflight_hip_variant_v7(abi, variant, rows, extra_probe_dims=[tail_dims(abi)])
    if not gate.passed:
        raise ValueError(f"{task_key}: gate0_preflight {gate.errors}")
    return MultiShapePortfolio(
        task_key=task_key, task_hash=abi.task_hash, shape_spec_version=spec["spec_version"],
        g0_candidate_id=source_id, abi=abi, variants={"__default__": variant},
        g0_source_py='def build(*args, **kwargs):\n    raise RuntimeError("B must use its own HIP source")\n',
    )
