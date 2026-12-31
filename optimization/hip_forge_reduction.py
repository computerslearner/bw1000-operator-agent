"""FP32 row reductions. The bounded decomposition is an optional M2 catalog primitive."""
from __future__ import annotations

from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant


_TWO_SUM = """        float sum = high + b;
        float z = sum - high;
        low += (high - (sum - z)) + (b - z);
        high = sum;"""

_PACKETS = """            for (int j = lane; j < count; j += TPR) {
                uint4 packet = packets[j];
                const __half2* halves = reinterpret_cast<const __half2*>(&packet);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 pair = __half22float2(halves[k]);
                    add(pair.x);
                    add(pair.y);
                }
            }"""

# Each stream adds at most 64 bounded inputs to 6144. The partial stays
# in [4096, 8192), so one FP32 step is 2^-11 and FastTwoSum applies.
_PAIRED_PACKETS = """
            if constexpr (bounded_row) {
                // Accumulate the two halves on independent, biased FP32 grids.
                float hx = offset, hy = offset, lx = 0.0f, ly = 0.0f;
                for (int j = lane; j < count; j += TPR) {
                    uint4 packet = packets[j];
                    const __half2* halves = reinterpret_cast<const __half2*>(&packet);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 x = __half22float2(halves[k]);
                        const float nx = hx + x.x, ny = hy + x.y;
                        lx += x.x - (nx - hx);
                        ly += x.y - (ny - hy);
                        hx = nx;
                        hy = ny;
                    }
                }
                high = (hx - offset) + (hy - offset);
                low = lx + ly;
            } else""" + " " + _PACKETS.lstrip()


def _operators(bounded):
    if not bounded:
        return _TWO_SUM, "add(other_high);"
    # The FP16 contract bounds ordinary inputs by 1. Around 6144 a binary32
    # ulp is 2^-11. At most 8192 high parts sum to <= 2^24 such units.
    # Residuals are multiples of 2^-24, with magnitude <= 2^-12. They can
    # round in large subtrees. Never split a partial sum as if it were an input.
    # This requires round-to-nearest FP32 arithmetic without reassociation.
    add = """        if constexpr (bounded_row) {
            const float bucket = (b + offset) - offset;
            high += bucket;
            low += b - bucket;
            return;
        }
""" + _TWO_SUM
    merge = "if constexpr (bounded_row) high += other_high; else add(other_high);"
    return add, merge


def wave_sum(*, rid, turn, attempt, parent, knobs):
    tpr, rows, vec = (knobs[k] for k in ("threads_per_row", "rows_per_block", "vec_width"))
    mode = knobs["accum_mode"]
    if (tpr not in (64, 128, 256, 512, 1024) or rows not in (1, 2, 4, 8) or vec not in (1, 2, 8)
            or (rows != 1 and tpr != 64) or mode not in ("compensated_fp32", "bounded_split_fp32")):
        raise ValueError("invalid FP32 reduction: multiple rows require a single wave per row")
    bounded = mode == "bounded_split_fp32"
    add, merge = _operators(bounded)
    packets = _PAIRED_PACKETS.lstrip("\n") if bounded else _PACKETS
    bounds = """
    constexpr int fp32_bits = 24;
    constexpr int bucket_bits = 11;
    constexpr float offset = 1.5f * (1 << (fp32_bits - 1 - bucket_bits));
    constexpr bool bounded_row = HIP_DIM_N <= (1 << (fp32_bits - bucket_bits));""" if bounded else ""
    symbol = f"sum_{'split' if bounded else 'pair'}_r{turn}_a{attempt}"
    src = f"""
extern "C" __global__ void __launch_bounds__({tpr * rows}) {symbol}(
    const __half* __restrict__ x, float* __restrict__ output
) {{
    constexpr int TPR = {tpr};
    constexpr int RPB = {rows};
    constexpr int VEC = {vec};{bounds}
    const int lane = threadIdx.x % TPR;
    const size_t row = static_cast<size_t>(blockIdx.x) * RPB + threadIdx.x / TPR;
    if (row >= HIP_DIM_M) return;
    const __half* ptr = x + row * HIP_DIM_N;
    float high = 0.0f;
    float low = 0.0f;
    auto add = [&](float b) {{
{add}
    }};
    int tail = 0;
    if constexpr (VEC == 8) {{
        if (hlk_is_aligned16(ptr)) {{
            const int count = HIP_DIM_N / 8;
            const uint4* packets = reinterpret_cast<const uint4*>(ptr);
            // @SLOT:REDUCE_MAIN_LOOP
{packets}
            // @END_SLOT:REDUCE_MAIN_LOOP
            tail = count * 8;
        }}
    }} else if constexpr (VEC == 2) {{
        if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {{
            const __half2* pairs = reinterpret_cast<const __half2*>(ptr);
            for (int j = lane; j < HIP_DIM_N / 2; j += TPR) {{
                const float2 pair = __half22float2(pairs[j]);
                add(pair.x);
                add(pair.y);
            }}
            tail = HIP_DIM_N - HIP_DIM_N % 2;
        }}
    }}
    for (int j = tail + lane; j < HIP_DIM_N; j += TPR) add(hlk_f16_to_f32(ptr[j]));
    auto merge_wave = [&]({"int active" if bounded else ""}) {{
        #pragma unroll
        for (int delta = {"active / 2" if bounded else "32"}; delta > 0; delta >>= 1) {{
            float other_high = __shfl_down(high, delta, 64);
            float other_low = __shfl_down(low, delta, 64);
            {merge}
            low += other_low;
        }}
    }};
    merge_wave({"64" if bounded else ""});
    if constexpr (TPR > 64) {{
        __shared__ float2 partial[16];
        if ((lane & 63) == 0) partial[lane >> 6] = make_float2(high, low);
        __syncthreads();
        if (lane < 64) {{
            float2 part = lane < TPR / 64 ? partial[lane] : make_float2(0.0f, 0.0f);
            high = part.x;
            low = part.y;
            merge_wave({"TPR / 64" if bounded else ""});
        }}
    }}
    if (lane == 0) output[row] = high + low;
}}
"""
    launch = HIPLaunchSpec(symbol, (tpr * rows, 1, 1), (f"ceildiv(HIP_DIM_M, {rows})", "1", "1"), "0")
    return HIPRegimeVariant(rid, src, launch, mode if bounded else "compensated_wave_fp32", parent, turn)
