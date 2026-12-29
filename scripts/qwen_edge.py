"""Compact, double-buffered BW1000 MMAC tiles for ragged matrix multiplication."""
from __future__ import annotations

from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant

FAMILY = "irregular_tail"
OPTIONS = {"edge32": (32, 32), "edge64": (64, 16)}

KERNEL = r"""
extern "C" __global__ void @SYMBOL@(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ output
) {
    constexpr int M = HIP_DIM_M, N = HIP_DIM_N, K = HIP_DIM_K;
    constexpr int T = @T@, BK = @BK@, V = BK / 4, S = T / 32;
    static_assert(T * V == 256, "one packed load per thread");
    constexpr int REST = K % BK;
    constexpr int STAGES = K / BK + (REST > 4);
    const int m0 = blockIdx.x * T, n0 = blockIdx.y * T;
    const int tid = threadIdx.x, lane = tid % 64;
    const int wm = tid / 128, wn = tid / 64 % 2;
    const int r = lane % 16, g = lane / 16;
    const int am = m0 + tid / V, bn = n0 + tid % T;
    const int ai = am < M ? am : M - 1;
    const int bj = bn < N ? bn : N - 1;
    const int ak = 4 * (tid % V), bk = 4 * (tid / T);
    __shared__ hlk_f16x4 tile_a[2][T][V + 1];
    __shared__ hlk_f16x4 tile_b[2][T][V + 1];
    hlk_f32x4 acc[S][S] = {};

    // Every lane reaches the barrier. A padded row or column duplicates
    // only an input of a discarded output, never a K term of a valid result.
    #pragma unroll 2
    for (int stage = 0; stage < STAGES; ++stage) {
        const int k0 = stage * BK;
        const int buf = stage & 1;
        hlk_f16x4 x = {}, y = {};
        if (REST <= 4 || stage < K / BK) {
            __builtin_memcpy(&x, a + (size_t)ai * K + k0 + ak, 8);
            #pragma unroll
            for (int l = 0; l < 4; ++l)
                y[l] = (_Float16)hlk_f16_to_f32(b[(size_t)(k0 + bk + l) * N + bj]);
        } else {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (k0 + ak + l < K)
                    x[l] = (_Float16)hlk_f16_to_f32(a[(size_t)ai * K + k0 + ak + l]);
                if (k0 + bk + l < K)
                    y[l] = (_Float16)hlk_f16_to_f32(b[(size_t)(k0 + bk + l) * N + bj]);
            }
        }
        tile_a[buf][tid / V][tid % V] = x;
        tile_b[buf][tid % T][tid / T] = y;
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < V; h += 4) {
            hlk_f16x4 va[S], vb[S];
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                va[i] = tile_a[buf][(wm * S + i) * 16 + r][h + g];
                vb[i] = tile_b[buf][(wn * S + i) * 16 + r][h + g];
            }
            #pragma unroll
            for (int i = 0; i < S; ++i) {
                #pragma unroll
                for (int j = 0; j < S; ++j)
                    acc[i][j] = hlk_mmac_f32_16x16x16_f16(va[i], vb[j], acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const int col = n0 + (wn * S + j) * 16 + hlk_mmac_c_col(lane);
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int row = m0 + (wm * S + i) * 16 + hlk_mmac_c_row(lane, z);
                if (row < M && col < N) {
                    float v = acc[i][j][z];
                    if (REST <= 4) {
                        #pragma unroll
                        for (int k = K - REST; k < K; ++k)
                            v += hlk_f16_to_f32(a[(size_t)row * K + k])
                                 * hlk_f16_to_f32(b[(size_t)k * N + col]);
                    }
                    output[(size_t)row * N + col] = hlk_f32_to_f16_rn(v);
                }
            }
        }
    }
}
"""


def make_edge(name, family):
    if name not in OPTIONS or family != FAMILY:
        raise ValueError("unsupported ragged MMAC variant")
    size, depth = OPTIONS[name]
    symbol = "qw_ragged_" + name
    src = KERNEL.replace("@T@", str(size)).replace("@BK@", str(depth)).replace("@SYMBOL@", symbol)
    launch = HIPLaunchSpec(symbol, (256, 1, 1), (f"ceildiv(HIP_DIM_M, {size})",
                                               f"ceildiv(HIP_DIM_N, {size})", "1"))
    return HIPRegimeVariant(family, src, launch, "ragged_mmac_" + name)
