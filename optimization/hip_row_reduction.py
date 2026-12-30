"""Composable row reduction for the generalization development campaign."""
from __future__ import annotations

import re

from optimization.hip_gfx936_library import GeneratedHIPKernel
from optimization.hip_multishape import HIPLaunchSpec

DOMAINS = {
    "wave_count": (1, 2, 4),
    "rows_per_block": (1, 2, 4, 8),
    "load_width": (1, 2, 8),
    "accumulators": (1, 2, 4),
    "local_compensation": (False, True),
    "compensated_levels": tuple(range(7)),
}


def row_sum_description():
    return {
        "operation": "Row sum of contiguous binary16 input with binary32 output and accumulators",
        "parameters": {key: list(values) for key, values in DOMAINS.items()},
        "constraints": ["More than one wave per row requires one row per block.",
                        "Rows use packed loads only when the row address is aligned to load_width * 2 bytes.",
                        "Compensated levels count final Wave64 stages that capture new shuffle rounding error. With zero levels, local compensation residuals still sum linearly when enabled.",
                        "Local compensation applies to each independent per-lane sum before cross-lane reduction."],
    }


def validate_row_sum(params):
    if set(params) != DOMAINS.keys():
        raise ValueError("must specify every row-sum parameter")
    for key, domain in DOMAINS.items():
        if not any(type(params[key]) is type(value) and params[key] == value for value in domain):
            raise ValueError(f"{key} outside supported domain")
    if params["wave_count"] > 1 and params["rows_per_block"] > 1:
        raise ValueError("cross-wave synchronization requires one row per block")


def make_row_sum(symbol, params):
    validate_row_sum(params)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol):
        raise ValueError("invalid HIP symbol")
    waves, rows = params["wave_count"], params["rows_per_block"]
    width, lanes = params["load_width"], params["accumulators"]
    local = int(params["local_compensation"])
    levels = params["compensated_levels"]
    source = f"""
extern "C" __global__ void {symbol}(const __half* __restrict__ x, float* __restrict__ y) {{
    constexpr int W = {waves}, R = {rows}, V = {width}, A = {lanes};
    constexpr int T = W * 64, LEVELS = {levels};
    const int row = blockIdx.x * R + threadIdx.x / T;
    const int lane = threadIdx.x % T;
    if (row >= HIP_DIM_M) return;
    const __half* input = x + size_t(row) * HIP_DIM_N;
    float values[A] = {{0}};
    float corrections[A] = {{0}};
    auto add = [&](int index, float element) {{
        if constexpr ({local}) hlk_kahan_add_f32(values[index], corrections[index], element);
        else values[index] += element;
    }};
    if constexpr (V > 1) {{
        if ((reinterpret_cast<uintptr_t>(input) & (2 * V - 1)) == 0) {{
            for (int i = lane; i < HIP_DIM_N / V; i += T) {{
                if constexpr (V == 8) {{
                    uint4 packed = reinterpret_cast<const uint4*>(input)[i];
                    const __half2* pairs = reinterpret_cast<const __half2*>(&packed);
                    #pragma unroll
                    for (int p = 0; p < V / 2; ++p) {{
                        float2 pair = __half22float2(pairs[p]);
                        add((2 * p) % A, pair.x);
                        add((2 * p + 1) % A, pair.y);
                    }}
                }} else {{
                    float2 pair = __half22float2(reinterpret_cast<const __half2*>(input)[i]);
                    add(0, pair.x);
                    add(1 % A, pair.y);
                }}
            }}
            for (int col = HIP_DIM_N / V * V + lane; col < HIP_DIM_N; col += T)
                add(0, hlk_f16_to_f32(input[col]));
        }} else {{
            int index = 0;
            for (int col = lane; col < HIP_DIM_N; col += T)
                add(index++ % A, hlk_f16_to_f32(input[col]));
        }}
    }} else {{
        int index = 0;
        for (int col = lane; col < HIP_DIM_N; col += T)
            add(index++ % A, hlk_f16_to_f32(input[col]));
    }}
    auto merge = [](float& high, float& low, float next_high, float next_low) {{
        float sum = high + next_high;
        float offset = sum - high;
        low = (low + next_low) + ((high - (sum - offset)) + (next_high - offset));
        high = sum;
    }};
    float high = values[0], low = -corrections[0];
    #pragma unroll
    for (int a = 1; a < A; ++a) {{
        if constexpr (LEVELS > 0 || {local}) merge(high, low, values[a], -corrections[a]);
        else high += values[a];
    }}
    #pragma unroll
    for (int step = 0; step < 6; ++step) {{
        int distance = 32 >> step;
        float other = __shfl_xor(high, distance, 64);
        if (step >= 6 - LEVELS) merge(high, low, other, __shfl_xor(low, distance, 64));
        else {{
            high += other;
            if constexpr ({local} || LEVELS > 0) low += __shfl_xor(low, distance, 64);
        }}
    }}
    if constexpr (W > 1) {{
        __shared__ float2 sums[W];
        if ((lane & 63) == 0) sums[lane / 64] = make_float2(high, low);
        __syncthreads();
        if (lane == 0) {{
            #pragma unroll
            for (int wave = 1; wave < W; ++wave) {{
                if constexpr (LEVELS > 0 || {local}) merge(high, low, sums[wave].x, sums[wave].y);
                else high += sums[wave].x;
            }}
            y[row] = high + low;
        }}
    }} else if (lane == 0) {{
        y[row] = high + low;
    }}
}}
"""
    launch = HIPLaunchSpec(symbol, (waves * 64 * rows, 1, 1), (f"ceildiv(M, {rows})", 1, 1))
    return GeneratedHIPKernel(symbol, source, launch, "row_sum_f16_f32", dict(params))
