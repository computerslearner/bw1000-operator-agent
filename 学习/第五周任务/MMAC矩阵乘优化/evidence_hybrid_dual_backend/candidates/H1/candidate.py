"""Auto-composed Hybrid Dual-Backend BW1000 FP16->FP32->FP16 MMAC kernel.

- Large 2D aligned (grid_m>=2, grid_n>=2, blocks>=80):
  HIP-Direct 128x256x32 (w2x4, pf=False, panel=8)
- Large 1D wide streaming (grid_m==1, blocks_128>=80):
  HIP-Direct 128x128x32 (w2x2, pf=True, panel=0)
- Small / Mid / Narrow / Odd-K:
  TileLang swizzled small=64x64x32, mid=64x64x32, fallback_large=128x128x32
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""

HIP_SOURCE = '#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cstdint>\n\nnamespace {\n\nusing half4_t = _Float16 __attribute__((ext_vector_type(4)));\nusing float4_t = float __attribute__((ext_vector_type(4)));\n\n__device__ __forceinline__ int b_swizzle(int col) {\n    return col ^ ((col >> 4) & 3);\n}\n\n__device__ __forceinline__ void swizzle_cta(\n    int& bm, int& bn, int grid_m, int grid_n, int panel_size\n) {\n    if (panel_size <= 1 || grid_m <= 1) {\n        bn = static_cast<int>(blockIdx.x);\n        bm = static_cast<int>(blockIdx.y);\n        return;\n    }\n    const int linear = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);\n    const int panel_blocks = panel_size * grid_n;\n    const int panel_id = linear / panel_blocks;\n    const int first_m = panel_id * panel_size;\n    const int cur_panel_m = min(grid_m - first_m, panel_size);\n    const int in_panel = linear - panel_id * panel_blocks;\n    bm = first_m + (in_panel % cur_panel_m);\n    bn = in_panel / cur_panel_m;\n}\n\ntemplate <int BM, int BN, int BK, int WM, int WN, int PANEL, bool REG_PF>\n__global__ __launch_bounds__(WM * WN * 64)\nvoid hip_mmac_gemm_aligned_kernel(\n    const __half* __restrict__ A,\n    const __half* __restrict__ B,\n    __half* __restrict__ C,\n    int M, int K, int N\n) {\n    constexpr int THREADS = WM * WN * 64;\n    constexpr int A_STRIDE_H4 = BK / 4 + 1;\n    constexpr int RM = BM / (WM * 16);\n    constexpr int RN = BN / (WN * 16);\n    constexpr int K_STEPS = BK / 16;\n\n    constexpr int A_VEC_TOTAL = (BM * BK) / 8;\n    constexpr int B_TILE_TOTAL = (BK / 4) * (BN / 4);\n    constexpr int A_LOADS = (A_VEC_TOTAL + THREADS - 1) / THREADS;\n    constexpr int B_LOADS = (B_TILE_TOTAL + THREADS - 1) / THREADS;\n\n    union SharedStorage {\n        struct {\n            __align__(16) half4_t A_lds[BM][A_STRIDE_H4];\n            __align__(16) half4_t B_lds[BK / 4][BN];\n        } ab;\n        __align__(16) _Float16 C_epi[WM * 16][BN];\n    };\n    __shared__ SharedStorage smem;\n\n    const int grid_m = M / BM;\n    const int grid_n = N / BN;\n    int bm, bn;\n    swizzle_cta(bm, bn, grid_m, grid_n, PANEL);\n\n    const int tid = static_cast<int>(threadIdx.x);\n    const int wid = tid >> 6;\n    const int lane = tid & 63;\n    const int warp_m = wid / WN;\n    const int warp_n = wid % WN;\n    const int lane_r = lane & 15;\n    const int lane_g = lane >> 4;\n\n    const int m_base = bm * BM;\n    const int n_base = bn * BN;\n    const int wm_base = warp_m * RM * 16 + lane_r;\n    const int wn_base = warp_n * RN * 16 + lane_r;\n\n    float4_t acc[RM][RN];\n    #pragma unroll\n    for (int i = 0; i < RM; ++i) {\n        #pragma unroll\n        for (int j = 0; j < RN; ++j) {\n            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n        }\n    }\n\n    const int num_k = K / BK;\n    if constexpr (REG_PF) {\n        // Single-buffer LDS + register-only prefetch (zero LDS doubling!)\n        #pragma unroll\n        for (int s = 0; s < A_LOADS; ++s) {\n            const int vidx = tid + s * THREADS;\n            if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {\n                const int r = (vidx * 8) / BK;\n                const int c = (vidx * 8) % BK;\n                const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + c);\n                const half4_t* hv = reinterpret_cast<const half4_t*>(&v);\n                smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];\n                smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];\n            }\n        }\n        #pragma unroll\n        for (int s = 0; s < B_LOADS; ++s) {\n            const int tidx = tid + s * THREADS;\n            if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {\n                const int k4 = tidx / (BN / 4);\n                const int col0 = (tidx % (BN / 4)) * 4;\n                const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 0) * N + (n_base + col0));\n                const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 1) * N + (n_base + col0));\n                const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 2) * N + (n_base + col0));\n                const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 3) * N + (n_base + col0));\n                smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {r0[0], r1[0], r2[0], r3[0]};\n                smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {r0[1], r1[1], r2[1], r3[1]};\n                smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {r0[2], r1[2], r2[2], r3[2]};\n                smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {r0[3], r1[3], r2[3], r3[3]};\n            }\n        }\n        __syncthreads();\n\n        for (int bk = 0; bk < num_k; ++bk) {\n            const int k_next = (bk + 1) * BK;\n            uint4 a_pf[A_LOADS];\n            half4_t b_pf0[B_LOADS], b_pf1[B_LOADS], b_pf2[B_LOADS], b_pf3[B_LOADS];\n            if (bk + 1 < num_k) {\n                #pragma unroll\n                for (int s = 0; s < A_LOADS; ++s) {\n                    const int vidx = tid + s * THREADS;\n                    if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {\n                        const int r = (vidx * 8) / BK;\n                        const int c = (vidx * 8) % BK;\n                        a_pf[s] = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_next + c));\n                    }\n                }\n                #pragma unroll\n                for (int s = 0; s < B_LOADS; ++s) {\n                    const int tidx = tid + s * THREADS;\n                    if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {\n                        const int k4 = tidx / (BN / 4);\n                        const int col0 = (tidx % (BN / 4)) * 4;\n                        b_pf0[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 0) * N + (n_base + col0));\n                        b_pf1[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 1) * N + (n_base + col0));\n                        b_pf2[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 2) * N + (n_base + col0));\n                        b_pf3[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 3) * N + (n_base + col0));\n                    }\n                }\n            }\n\n            #pragma unroll\n            for (int ki = 0; ki < K_STEPS; ++ki) {\n                const int k4_lds = ki * 4 + lane_g;\n                half4_t a_frag[RM];\n                half4_t b_frag[RN];\n                #pragma unroll\n                for (int i = 0; i < RM; ++i) {\n                    a_frag[i] = smem.ab.A_lds[wm_base + i * 16][k4_lds];\n                }\n                #pragma unroll\n                for (int j = 0; j < RN; ++j) {\n                    b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];\n                }\n                #pragma unroll\n                for (int i = 0; i < RM; ++i) {\n                    #pragma unroll\n                    for (int j = 0; j < RN; ++j) {\n                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);\n                    }\n                }\n            }\n\n            if (bk + 1 < num_k) {\n                __syncthreads();\n                #pragma unroll\n                for (int s = 0; s < A_LOADS; ++s) {\n                    const int vidx = tid + s * THREADS;\n                    if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {\n                        const int r = (vidx * 8) / BK;\n                        const int c = (vidx * 8) % BK;\n                        const half4_t* hv = reinterpret_cast<const half4_t*>(&a_pf[s]);\n                        smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];\n                        smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];\n                    }\n                }\n                #pragma unroll\n                for (int s = 0; s < B_LOADS; ++s) {\n                    const int tidx = tid + s * THREADS;\n                    if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {\n                        const int k4 = tidx / (BN / 4);\n                        const int col0 = (tidx % (BN / 4)) * 4;\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {b_pf0[s][0], b_pf1[s][0], b_pf2[s][0], b_pf3[s][0]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {b_pf0[s][1], b_pf1[s][1], b_pf2[s][1], b_pf3[s][1]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {b_pf0[s][2], b_pf1[s][2], b_pf2[s][2], b_pf3[s][2]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {b_pf0[s][3], b_pf1[s][3], b_pf2[s][3], b_pf3[s][3]};\n                    }\n                }\n                __syncthreads();\n            }\n        }\n    } else {\n        for (int bk = 0; bk < num_k; ++bk) {\n            const int k_off = bk * BK;\n            #pragma unroll\n            for (int s = 0; s < A_LOADS; ++s) {\n                const int vidx = tid + s * THREADS;\n                if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {\n                    const int r = (vidx * 8) / BK;\n                    const int c = (vidx * 8) % BK;\n                    const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));\n                    const half4_t* hv = reinterpret_cast<const half4_t*>(&v);\n                    smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];\n                    smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];\n                }\n            }\n            #pragma unroll\n            for (int s = 0; s < B_LOADS; ++s) {\n                const int tidx = tid + s * THREADS;\n                if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {\n                    const int k4 = tidx / (BN / 4);\n                    const int col0 = (tidx % (BN / 4)) * 4;\n                    const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 0) * N + (n_base + col0));\n                    const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 1) * N + (n_base + col0));\n                    const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 2) * N + (n_base + col0));\n                    const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 3) * N + (n_base + col0));\n                    smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {r0[0], r1[0], r2[0], r3[0]};\n                    smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {r0[1], r1[1], r2[1], r3[1]};\n                    smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {r0[2], r1[2], r2[2], r3[2]};\n                    smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {r0[3], r1[3], r2[3], r3[3]};\n                }\n            }\n            __syncthreads();\n\n            #pragma unroll\n            for (int ki = 0; ki < K_STEPS; ++ki) {\n                const int k4_lds = ki * 4 + lane_g;\n                half4_t a_frag[RM];\n                half4_t b_frag[RN];\n                #pragma unroll\n                for (int i = 0; i < RM; ++i) {\n                    a_frag[i] = smem.ab.A_lds[wm_base + i * 16][k4_lds];\n                }\n                #pragma unroll\n                for (int j = 0; j < RN; ++j) {\n                    b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];\n                }\n                #pragma unroll\n                for (int i = 0; i < RM; ++i) {\n                    #pragma unroll\n                    for (int j = 0; j < RN; ++j) {\n                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);\n                    }\n                }\n            }\n            __syncthreads();\n        }\n    }\n\n    // Union-staged 128-bit coalesced uint4 C epilogue (zero extra LDS)\n    constexpr int C_EPI_VECS = (WM * 16 * BN) / 8;\n    const int sm_r = warp_m * 16 + lane_r;\n    #pragma unroll\n    for (int i = 0; i < RM; ++i) {\n        __syncthreads();\n        #pragma unroll\n        for (int j = 0; j < RN; ++j) {\n            const int sm_c = (warp_n * RN + j) * 16 + lane_g;\n            smem.C_epi[sm_r][sm_c + 0] = static_cast<_Float16>(acc[i][j][0]);\n            smem.C_epi[sm_r][sm_c + 4] = static_cast<_Float16>(acc[i][j][1]);\n            smem.C_epi[sm_r][sm_c + 8] = static_cast<_Float16>(acc[i][j][2]);\n            smem.C_epi[sm_r][sm_c + 12] = static_cast<_Float16>(acc[i][j][3]);\n        }\n        __syncthreads();\n        #pragma unroll\n        for (int idx = tid; idx < C_EPI_VECS; idx += THREADS) {\n            const int r_loc = (idx * 8) / BN;\n            const int c_loc = (idx * 8) % BN;\n            const int wm_idx = r_loc >> 4;\n            const int r_in_w = r_loc & 15;\n            const int gm = m_base + (wm_idx * RM + i) * 16 + r_in_w;\n            *reinterpret_cast<uint4*>(C + gm * N + (n_base + c_loc)) =\n                *reinterpret_cast<const uint4*>(&smem.C_epi[r_loc][c_loc]);\n        }\n    }\n}\n\ntemplate <int BM, int BN, int BK, int WM, int WN>\n__global__ __launch_bounds__(WM * WN * 64)\nvoid hip_mmac_gemm_tail_kernel(\n    const __half* __restrict__ A,\n    const __half* __restrict__ B,\n    __half* __restrict__ C,\n    int M, int K, int N\n) {\n    constexpr int THREADS = WM * WN * 64;\n    constexpr int PAD_A = 8;\n    constexpr int STRIDE_A = BK + PAD_A;\n    constexpr int RM = BM / (WM * 16);\n    constexpr int RN = BN / (WN * 16);\n    constexpr int K_STEPS = BK / 16;\n    constexpr int B_TILE_TOTAL = (BK / 4) * (BN / 4);\n    constexpr int B_LOADS = (B_TILE_TOTAL + THREADS - 1) / THREADS;\n\n    union TailShared {\n        struct {\n            __align__(16) _Float16 A_lds[BM][STRIDE_A];\n            __align__(16) half4_t B_lds[BK / 4][BN];\n        } ab;\n        __align__(16) _Float16 C_epi[WM * 16][BN];\n    };\n    __shared__ TailShared smem;\n\n    const int bn = static_cast<int>(blockIdx.x);\n    const int bm = static_cast<int>(blockIdx.y);\n    const int tid = static_cast<int>(threadIdx.x);\n    const int wid = tid >> 6;\n    const int lane = tid & 63;\n    const int warp_m = wid / WN;\n    const int warp_n = wid % WN;\n    const int lane_r = lane & 15;\n    const int lane_g = lane >> 4;\n    const int m_base = bm * BM;\n    const int n_base = bn * BN;\n    const int wm_base = warp_m * RM * 16 + lane_r;\n    const int wn_base = warp_n * RN * 16 + lane_r;\n    const bool full_mn = (m_base + BM <= M) && (n_base + BN <= N);\n    const bool b_vec4_ok = full_mn && ((N & 3) == 0);\n    const _Float16* __restrict__ A_f16 = reinterpret_cast<const _Float16*>(A);\n    const _Float16* __restrict__ B_f16 = reinterpret_cast<const _Float16*>(B);\n\n    float4_t acc[RM][RN];\n    #pragma unroll\n    for (int i = 0; i < RM; ++i)\n        #pragma unroll\n        for (int j = 0; j < RN; ++j)\n            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};\n\n    const int num_k = (K + BK - 1) / BK;\n    for (int bk = 0; bk < num_k; ++bk) {\n        const int k_off = bk * BK;\n        const bool full_k = (k_off + BK <= K);\n\n        if (full_mn && full_k) {\n            #pragma unroll\n            for (int idx = tid; idx < BM * BK; idx += THREADS) {\n                const int r = idx / BK;\n                const int c = idx % BK;\n                smem.ab.A_lds[r][c] = A_f16[(m_base + r) * K + (k_off + c)];\n            }\n            if (b_vec4_ok) {\n                #pragma unroll\n                for (int s = 0; s < B_LOADS; ++s) {\n                    const int tidx = tid + s * THREADS;\n                    if (tidx < B_TILE_TOTAL) {\n                        const int k4 = tidx / (BN / 4);\n                        const int col0 = (tidx % (BN / 4)) * 4;\n                        const half4_t r0 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 0) * N + (n_base + col0));\n                        const half4_t r1 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 1) * N + (n_base + col0));\n                        const half4_t r2 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 2) * N + (n_base + col0));\n                        const half4_t r3 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 3) * N + (n_base + col0));\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {r0[0], r1[0], r2[0], r3[0]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {r0[1], r1[1], r2[1], r3[1]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {r0[2], r1[2], r2[2], r3[2]};\n                        smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {r0[3], r1[3], r2[3], r3[3]};\n                    }\n                }\n            } else {\n                for (int idx = tid; idx < (BK / 4) * BN; idx += THREADS) {\n                    const int k4 = idx / BN;\n                    const int c = idx % BN;\n                    const int gn = n_base + c;\n                    smem.ab.B_lds[k4][b_swizzle(c)] = {\n                        B_f16[(k_off + k4 * 4 + 0) * N + gn],\n                        B_f16[(k_off + k4 * 4 + 1) * N + gn],\n                        B_f16[(k_off + k4 * 4 + 2) * N + gn],\n                        B_f16[(k_off + k4 * 4 + 3) * N + gn],\n                    };\n                }\n            }\n        } else {\n            for (int idx = tid; idx < BM * BK; idx += THREADS) {\n                const int r = idx / BK;\n                const int c = idx % BK;\n                const int gm = m_base + r;\n                const int gk = k_off + c;\n                smem.ab.A_lds[r][c] = (gm < M && gk < K) ? A_f16[gm * K + gk] : static_cast<_Float16>(0.0f);\n            }\n            for (int idx = tid; idx < (BK / 4) * BN; idx += THREADS) {\n                const int k4 = idx / BN;\n                const int c = idx % BN;\n                const int gn = n_base + c;\n                const int k0 = k_off + k4 * 4;\n                smem.ab.B_lds[k4][b_swizzle(c)] = {\n                    (k0 + 0 < K && gn < N) ? B_f16[(k0 + 0) * N + gn] : static_cast<_Float16>(0.0f),\n                    (k0 + 1 < K && gn < N) ? B_f16[(k0 + 1) * N + gn] : static_cast<_Float16>(0.0f),\n                    (k0 + 2 < K && gn < N) ? B_f16[(k0 + 2) * N + gn] : static_cast<_Float16>(0.0f),\n                    (k0 + 3 < K && gn < N) ? B_f16[(k0 + 3) * N + gn] : static_cast<_Float16>(0.0f),\n                };\n            }\n        }\n        __syncthreads();\n        #pragma unroll\n        for (int ki = 0; ki < K_STEPS; ++ki) {\n            const int k_lds = ki * 16 + lane_g * 4;\n            const int k4_lds = ki * 4 + lane_g;\n            half4_t a_frag[RM];\n            half4_t b_frag[RN];\n            #pragma unroll\n            for (int i = 0; i < RM; ++i)\n                a_frag[i] = *reinterpret_cast<const half4_t*>(&smem.ab.A_lds[wm_base + i * 16][k_lds]);\n            #pragma unroll\n            for (int j = 0; j < RN; ++j)\n                b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];\n            #pragma unroll\n            for (int i = 0; i < RM; ++i)\n                #pragma unroll\n                for (int j = 0; j < RN; ++j)\n                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);\n        }\n        __syncthreads();\n    }\n\n    if (full_mn && ((N & 7) == 0)) {\n        constexpr int C_EPI_VECS = (WM * 16 * BN) / 8;\n        const int sm_r = warp_m * 16 + lane_r;\n        #pragma unroll\n        for (int i = 0; i < RM; ++i) {\n            __syncthreads();\n            #pragma unroll\n            for (int j = 0; j < RN; ++j) {\n                const int sm_c = (warp_n * RN + j) * 16 + lane_g;\n                smem.C_epi[sm_r][sm_c + 0] = static_cast<_Float16>(acc[i][j][0]);\n                smem.C_epi[sm_r][sm_c + 4] = static_cast<_Float16>(acc[i][j][1]);\n                smem.C_epi[sm_r][sm_c + 8] = static_cast<_Float16>(acc[i][j][2]);\n                smem.C_epi[sm_r][sm_c + 12] = static_cast<_Float16>(acc[i][j][3]);\n            }\n            __syncthreads();\n            #pragma unroll\n            for (int idx = tid; idx < C_EPI_VECS; idx += THREADS) {\n                const int r_loc = (idx * 8) / BN;\n                const int c_loc = (idx * 8) % BN;\n                const int wm_idx = r_loc >> 4;\n                const int r_in_w = r_loc & 15;\n                const int gm = m_base + (wm_idx * RM + i) * 16 + r_in_w;\n                *reinterpret_cast<uint4*>(C + gm * N + (n_base + c_loc)) =\n                    *reinterpret_cast<const uint4*>(&smem.C_epi[r_loc][c_loc]);\n            }\n        }\n    } else {\n        #pragma unroll\n        for (int i = 0; i < RM; ++i) {\n            const int gm = m_base + (warp_m * RM + i) * 16 + lane_r;\n            if (gm < M) {\n                #pragma unroll\n                for (int j = 0; j < RN; ++j) {\n                    const int gn_base = n_base + (warp_n * RN + j) * 16 + lane_g;\n                    if (gn_base + 0 < N) C[gm * N + gn_base + 0] = __float2half(acc[i][j][0]);\n                    if (gn_base + 4 < N) C[gm * N + gn_base + 4] = __float2half(acc[i][j][1]);\n                    if (gn_base + 8 < N) C[gm * N + gn_base + 8] = __float2half(acc[i][j][2]);\n                    if (gn_base + 12 < N) C[gm * N + gn_base + 12] = __float2half(acc[i][j][3]);\n                }\n            }\n        }\n    }\n}\n\ntemplate <int BM, int BN, int BK, int WM, int WN, int PANEL, bool PREFETCH>\ninline void launch_mmac(const __half* A, const __half* B, __half* C, int M, int K, int N, hipStream_t stream) {\n    dim3 block(static_cast<unsigned int>(WM * WN * 64));\n    if ((M % BM == 0) && (N % BN == 0) && (K % BK == 0)) {\n        dim3 grid(static_cast<unsigned int>(N / BN), static_cast<unsigned int>(M / BM));\n        hipLaunchKernelGGL(\n            (hip_mmac_gemm_aligned_kernel<BM, BN, BK, WM, WN, PANEL, PREFETCH>),\n            grid, block, 0, stream, A, B, C, M, K, N\n        );\n    } else {\n        dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN), static_cast<unsigned int>((M + BM - 1) / BM));\n        hipLaunchKernelGGL(\n            (hip_mmac_gemm_tail_kernel<BM, BN, BK, WM, WN>),\n            grid, block, 0, stream, A, B, C, M, K, N\n        );\n    }\n}\n\n}  // namespace\n\nvoid hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C) {\n    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA/HCU tensors required");\n    TORCH_CHECK(A.scalar_type() == torch::kFloat16 && B.scalar_type() == torch::kFloat16 && C.scalar_type() == torch::kFloat16, "FP16 required");\n    TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(), "Contiguous tensors required");\n    const int M = static_cast<int>(A.size(0));\n    const int K = static_cast<int>(A.size(1));\n    const int N = static_cast<int>(B.size(1));\n    const __half* a_ptr = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());\n    const __half* b_ptr = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());\n    __half* c_ptr = reinterpret_cast<__half*>(C.data_ptr<at::Half>());\n    hipStream_t stream = at::cuda::getCurrentCUDAStream();\n\n    const int blocks_128 = ((M + 127) / 128) * ((N + 127) / 128);\n    const int grid_m_large = M / 128;\n    const int grid_n_large = N / 256;\n    const int blocks_mid = ((M + 128 - 1) / 128) * ((N + 128 - 1) / 128);\n    if (grid_m_large >= 2 && grid_n_large >= 2 && grid_m_large * grid_n_large >= 80) {\n        launch_mmac<128, 256, 32, 2, 4, 8, false>(a_ptr, b_ptr, c_ptr, M, K, N, stream);\n    } else if (blocks_128 >= 80 && M == 128 && N >= 128) {\n        launch_mmac<128, 128, 32, 2, 2, 0, true>(a_ptr, b_ptr, c_ptr, M, K, N, stream);\n    } else if (M < 128 || N < 128 || blocks_mid < (80 / 4)) {\n        launch_mmac<64, 64, 32, 2, 2, 0, false>(a_ptr, b_ptr, c_ptr, M, K, N, stream);\n    } else {\n        launch_mmac<128, 128, 32, 2, 2, 0, true>(a_ptr, b_ptr, c_ptr, M, K, N, stream);\n    }\n}\n'

_HIP_CACHE = {}


def _get_hip_fn(arch):
    if arch in _HIP_CACHE:
        return _HIP_CACHE[arch]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    h = hashlib.sha256(f"{arch}:{HIP_SOURCE}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_hybrid_{h}"
    cache_root = os.environ.get("HLK_HIP_CACHE_DIR")
    bdir_str = None
    if cache_root:
        bdir = Path(cache_root) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=HIP_SOURCE,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_mmac_gemm_fp16
    _HIP_CACHE[arch] = fn
    return fn


def _build_small(m, k, n, arch):
    all_div = (m % 64 == 0) and (n % 64 == 0) and (k % 32 == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 64, m // 64, threads=128) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((64, 32), "float16")
                right = T.alloc_shared((32, 64), "float16")
                acc = T.alloc_fragment((64, 64), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // 32):
                    T.copy(A[bm * 64, bk * 32], left)
                    T.copy(B[bk * 32, bn * 64], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(64, 64):
                    C[bm * 64 + i, bn * 64 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_fast, target={"kind": "hcu", "mcpu": arch})

    mn_div = (m % 64 == 0) and (n % 64 == 0)
    if mn_div and k >= 32:
        k_full = k // 32
        k_rem_base = k_full * 32
        @T.prim_func
        def gemm_k_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 64, m // 64, threads=128) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((64, 32), "float16")
                right = T.alloc_shared((32, 64), "float16")
                acc = T.alloc_fragment((64, 64), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k_full):
                    T.copy(A[bm * 64, bk * 32], left)
                    T.copy(B[bk * 32, bn * 64], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, kk in T.Parallel(64, 32):
                    gk = k_rem_base + kk
                    left[i, kk] = T.if_then_else(gk < k, A[bm * 64 + i, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 64):
                    gk = k_rem_base + kk
                    right[kk, j] = T.if_then_else(gk < k, B[gk, bn * 64 + j], T.Cast("float16", 0.0))
                T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(64, 64):
                    C[bm * 64 + i, bn * 64 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_k_tail, target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, 64), T.ceildiv(m, 64), threads=128) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((64, 32), "float16")
            right = T.alloc_shared((32, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, 32)):
                for i, kk in T.Parallel(64, 32):
                    gm = bm * 64 + i
                    gk = bk * 32 + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 64):
                    gk = bk * 32 + kk
                    gn = bn * 64 + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(64, 64):
                gm = bm * 64 + i
                gn = bn * 64 + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})


def _build_mid(m, k, n, arch):
    all_div = (m % 64 == 0) and (n % 64 == 0) and (k % 32 == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 64, m // 64, threads=128) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((64, 32), "float16")
                right = T.alloc_shared((32, 64), "float16")
                acc = T.alloc_fragment((64, 64), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // 32):
                    T.copy(A[bm * 64, bk * 32], left)
                    T.copy(B[bk * 32, bn * 64], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(64, 64):
                    C[bm * 64 + i, bn * 64 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_fast, target={"kind": "hcu", "mcpu": arch})

    mn_div = (m % 64 == 0) and (n % 64 == 0)
    if mn_div and k >= 32:
        k_full = k // 32
        k_rem_base = k_full * 32
        @T.prim_func
        def gemm_k_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 64, m // 64, threads=128) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((64, 32), "float16")
                right = T.alloc_shared((32, 64), "float16")
                acc = T.alloc_fragment((64, 64), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k_full):
                    T.copy(A[bm * 64, bk * 32], left)
                    T.copy(B[bk * 32, bn * 64], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, kk in T.Parallel(64, 32):
                    gk = k_rem_base + kk
                    left[i, kk] = T.if_then_else(gk < k, A[bm * 64 + i, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 64):
                    gk = k_rem_base + kk
                    right[kk, j] = T.if_then_else(gk < k, B[gk, bn * 64 + j], T.Cast("float16", 0.0))
                T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(64, 64):
                    C[bm * 64 + i, bn * 64 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_k_tail, target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, 64), T.ceildiv(m, 64), threads=128) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((64, 32), "float16")
            right = T.alloc_shared((32, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, 32)):
                for i, kk in T.Parallel(64, 32):
                    gm = bm * 64 + i
                    gk = bk * 32 + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 64):
                    gk = bk * 32 + kk
                    gn = bn * 64 + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(64, 64):
                gm = bm * 64 + i
                gn = bn * 64 + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})


def _build_large(m, k, n, arch):
    all_div = (m % 128 == 0) and (n % 128 == 0) and (k % 32 == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 128, m // 128, threads=256) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                T.use_swizzle(panel_size=8)
                left = T.alloc_shared((128, 32), "float16")
                right = T.alloc_shared((32, 128), "float16")
                acc = T.alloc_fragment((128, 128), "float32")
                T.clear(acc)
                for bk in T.serial(k // 32):
                    T.copy(A[bm * 128, bk * 32], left)
                    T.copy(B[bk * 32, bn * 128], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(128, 128):
                    C[bm * 128 + i, bn * 128 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_fast, target={"kind": "hcu", "mcpu": arch})

    mn_div = (m % 128 == 0) and (n % 128 == 0)
    if mn_div and k >= 32:
        k_full = k // 32
        k_rem_base = k_full * 32
        @T.prim_func
        def gemm_k_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 128, m // 128, threads=256) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                T.use_swizzle(panel_size=8)
                left = T.alloc_shared((128, 32), "float16")
                right = T.alloc_shared((32, 128), "float16")
                acc = T.alloc_fragment((128, 128), "float32")
                T.clear(acc)
                for bk in T.serial(k_full):
                    T.copy(A[bm * 128, bk * 32], left)
                    T.copy(B[bk * 32, bn * 128], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, kk in T.Parallel(128, 32):
                    gk = k_rem_base + kk
                    left[i, kk] = T.if_then_else(gk < k, A[bm * 128 + i, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 128):
                    gk = k_rem_base + kk
                    right[kk, j] = T.if_then_else(gk < k, B[gk, bn * 128 + j], T.Cast("float16", 0.0))
                T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(128, 128):
                    C[bm * 128 + i, bn * 128 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_k_tail, target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, 128), T.ceildiv(m, 128), threads=256) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((128, 32), "float16")
            right = T.alloc_shared((32, 128), "float16")
            acc = T.alloc_fragment((128, 128), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, 32)):
                for i, kk in T.Parallel(128, 32):
                    gm = bm * 128 + i
                    gk = bk * 32 + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 128):
                    gk = bk * 32 + kk
                    gn = bn * 128 + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(128, 128):
                gm = bm * 128 + i
                gn = bn * 128 + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})


_MID_TILE_M = 64
_MID_TILE_N = 64
_LARGE_TILE_M = 128
_LARGE_TILE_N = 128
_HIP_L_TM = 128
_HIP_L_TN = 256
_HIP_L_TK = 32
_HIP_W_TM = 128
_HIP_W_TN = 128
_HIP_W_TK = 32
_CU_THRESHOLD = 80


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    # Route 1: Large aligned 2D compute-heavy matrices -> HIP-Direct 128x256x32
    if (m % _HIP_L_TM == 0) and (n % _HIP_L_TN == 0) and (k % _HIP_L_TK == 0):
        gm_h = m // _HIP_L_TM
        gn_h = n // _HIP_L_TN
        if gm_h >= 2 and gn_h >= 2 and (gm_h * gn_h) >= _CU_THRESHOLD:
            return _get_hip_fn(arch)

    # Route 2: Large aligned 1D wide streaming matrices -> HIP-Direct 128x128x32 (REG_PF)
    if (m % _HIP_W_TM == 0) and (n % _HIP_W_TN == 0) and (k % _HIP_W_TK == 0):
        gm_w = m // _HIP_W_TM
        gn_w = n // _HIP_W_TN
        if gm_w == 1 and gn_w >= _CU_THRESHOLD:
            return _get_hip_fn(arch)

    # Route 3: Small / Mid / Narrow / Odd-K -> TileLang swizzled + fast K-tail
    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    blocks_mid = ((m + _MID_TILE_M - 1) // _MID_TILE_M) * ((n + _MID_TILE_N - 1) // _MID_TILE_N)
    if blocks_128 >= _CU_THRESHOLD and m >= _LARGE_TILE_M and n >= _LARGE_TILE_N:
        return _build_large(m, k, n, arch)
    if m < _MID_TILE_M or n < _MID_TILE_N or blocks_mid < (_CU_THRESHOLD // 4):
        return _build_small(m, k, n, arch)
    return _build_mid(m, k, n, arch)
