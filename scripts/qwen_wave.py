"""Bounded BW1000 wave-tile candidates for the Qwen development portfolio."""
from __future__ import annotations

from optimization.hip_gfx936_library import make_mmac_gemm_v2_hip
from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant

OPTIONS = ("direct16", "direct32", "lds32")
FAMILIES = ("medium_cu_fill", "irregular_tail")

# A single 64-lane wave computes TM*2 MMAC tiles. Interleaved columns let
# adjacent lanes load 32 consecutive B values without transposition in LDS.
# The tail never reads through the end of a physical row, even for K/N=1.
DIRECT = r"""
extern "C" __global__ void @SYMBOL@(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ output
) {
    constexpr int TM = @TM@;
    constexpr int M = HIP_DIM_M, N = HIP_DIM_N, K = HIP_DIM_K;
    const int lane = threadIdx.x;
    const int row = lane & 15;
    const int ksub = (lane >> 4) * 4;
    const int m0 = blockIdx.x * (16 * TM);
    const int n0 = blockIdx.y * 32;
    const int col = n0 + 2 * row;
    hlk_f32x4 accum[TM][2] = {};

    // The main loop has no K predicates. memcpy permits unaligned rows.
    #pragma unroll 4
    for (int k0 = 0; k0 < K / 16 * 16; k0 += 16) {
        hlk_f16x4 x[TM] = {}, y[2] = {};
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            int i = m0 + t * 16 + row;
            if (M % (16 * TM) == 0 || i < M)
                __builtin_memcpy(&x[t], a + (size_t)i * K + k0 + ksub, 8);
        }
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            size_t offset = (size_t)(k0 + ksub + l) * N + col;
            if (N % 32 == 0 || col + 1 < N) {
                _Float16 pair[2];
                __builtin_memcpy(pair, b + offset, 4);
                y[0][l] = pair[0];
                y[1][l] = pair[1];
            } else if (col < N) {
                y[0][l] = (_Float16)hlk_f16_to_f32(b[offset]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                accum[t][j] = hlk_mmac_f32_16x16x16_f16(x[t], y[j], accum[t][j]);
        }
    }
    if (K % 16 != 0) {
        hlk_f16x4 x[TM] = {}, y[2] = {};
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int k = K / 16 * 16 + ksub + l;
            if (k < K) {
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    int i = m0 + t * 16 + row;
                    if (i < M) x[t][l] = (_Float16)hlk_f16_to_f32(a[(size_t)i * K + k]);
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (col + j < N) y[j][l] = (_Float16)hlk_f16_to_f32(b[(size_t)k * N + col + j]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                accum[t][j] = hlk_mmac_f32_16x16x16_f16(x[t], y[j], accum[t][j]);
        }
    }
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int i = m0 + t * 16 + hlk_mmac_c_row(lane, l);
            if (i < M) {
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (col + j < N)
                        output[(size_t)i * N + col + j] = hlk_f32_to_f16_rn(accum[t][j][l]);
            }
        }
    }
}
"""


def make_variant(name, family):
    if name not in OPTIONS or family not in FAMILIES:
        raise ValueError("unsupported wave configuration")
    symbol = f"qw_{family}_{name}"
    if name == "lds32":
        kernel = make_mmac_gemm_v2_hip(symbol=symbol, bm=32, bn=32, bk=32, wm=2, wn=2,
                                       pipeline="reg_prefetch", b_layout="transposed_vec4")
        return HIPRegimeVariant(family, kernel.hip_source, kernel.launch_spec, kernel.primitive_id)
    tm = 1 if name == "direct16" else 2
    src = DIRECT.replace("@SYMBOL@", symbol).replace("@TM@", str(tm))
    plan = HIPLaunchSpec(symbol, (64, 1, 1), (f"ceildiv(HIP_DIM_M, {16 * tm})",
                                            "ceildiv(HIP_DIM_N, 32)", "1"))
    return HIPRegimeVariant(family, src, plan, "wave64_mmac_" + name)
