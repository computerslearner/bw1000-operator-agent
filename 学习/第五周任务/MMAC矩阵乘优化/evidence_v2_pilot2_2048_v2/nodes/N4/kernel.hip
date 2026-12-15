#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using float4_t = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int b_swizzle(int col) {
    return col ^ ((col >> 4) & 3);
}

__device__ __forceinline__ void swizzle_cta(int& bm, int& bn, int grid_m, int grid_n, int panel_size) {
    if (panel_size <= 1 || grid_m <= 1) {
        bn = static_cast<int>(blockIdx.x);
        bm = static_cast<int>(blockIdx.y);
        return;
    }
    const int linear = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int panel_blocks = panel_size * grid_n;
    const int panel_id = linear / panel_blocks;
    const int first_m = panel_id * panel_size;
    const int cur_panel_m = min(grid_m - first_m, panel_size);
    const int in_panel = linear - panel_id * panel_blocks;
    bm = first_m + (in_panel % cur_panel_m);
    bn = in_panel / cur_panel_m;
}

// Current champion 128x256x32 FP16->FP32->FP16 v_mmac kernel (~129 us kernel / 133 us wall on 2048^3).
// Known residual bottlenecks from triple-PMC & ISA:
// 1. lds_bank_conflict_pct = 13.69% (from A_lds write side + C_epi 16-bit writes).
// 2. No global/LDS latency overlap with v_mmac (no register Ping-Pong or sched_barrier).
// 3. 64 scalar 16-bit LDS writes in C_epi + 8 epilogue __syncthreads() barriers.
__global__ __launch_bounds__(512)
void mmac_2048_base_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {
    constexpr int BM = 128, BN = 256, BK = 32;
    constexpr int WM = 2, WN = 4, THREADS = 512, PANEL = 8;
    constexpr int RM = BM / (WM * 16); // 4
    constexpr int RN = BN / (WN * 16); // 4
    constexpr int A_STRIDE_H4 = BK / 4 + 1; // 9

    union SharedStorage {
        struct {
            __align__(16) half4_t A_lds[BM][A_STRIDE_H4];
            __align__(16) half4_t B_lds[BK / 4][BN];
        } ab;
    };
    __shared__ SharedStorage smem;

    int bm, bn;
    swizzle_cta(bm, bn, M / BM, N / BN, PANEL);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;

    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int num_k = K / BK;
    for (int bk = 0; bk < num_k; ++bk) {
        const int k_off = bk * BK;
        // A: 128*32/8 = 512 uint4 -> 1 per thread
        {
            const int r = (tid * 8) / BK;
            const int c = (tid * 8) % BK;
            const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));
            const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
            smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];
            smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];
        }
        // B: (32/4)*(256/4) = 512 4x4 tiles -> 1 per thread
        {
            const int k4 = tid / (BN / 4);
            const int col0 = (tid % (BN / 4)) * 4;
            const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 0) * N + (n_base + col0));
            const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 1) * N + (n_base + col0));
            const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 2) * N + (n_base + col0));
            const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 3) * N + (n_base + col0));
            smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {r0[0], r1[0], r2[0], r3[0]};
            smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {r0[1], r1[1], r2[1], r3[1]};
            smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {r0[2], r1[2], r2[2], r3[2]};
            smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {r0[3], r1[3], r2[3], r3[3]};
        }
        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k4_lds = ki * 4 + lane_g;
            half4_t a_frag[RM];
            half4_t b_frag[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_frag[i] = smem.ab.A_lds[wm_base + i * 16][k4_lds];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Warp-shuffle transpose epilogue. MMAC layout: lane (r,g) holds C[r][g + 4*i], i=0..3.
    // Target: lane (r,g) must hold CONTIGUOUS cols C[r][g*4 + p], p=0..3, and
    //   C[r][g*4+p] lives in register p of lane (r,p)  =>  out[p] = shfl_xor(acc[p], (g^p)<<4).
    // Result: 1x 8-byte half4 store per (i,j), zero LDS staging, zero extra barriers.
    const int gm0 = m_base + warp_m * RM * 16 + lane_r;
    const int gn0 = n_base + warp_n * RN * 16 + lane_g * 4;
    const int mx1 = (lane_g ^ 1) << 4;
    const int mx2 = (lane_g ^ 2) << 4;
    const int mx3 = (lane_g ^ 3) << 4;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const float4_t src = acc[i][j];
            const float out0 = (lane_g == 0) ? src[0] : __shfl_xor(src[0], mx1, 64);
            const float out1 = (lane_g == 1) ? src[1] : __shfl_xor(src[1], mx1, 64);
            const float out2 = (lane_g == 2) ? src[2] : __shfl_xor(src[2], mx2, 64);
            const float out3 = (lane_g == 3) ? src[3] : __shfl_xor(src[3], mx3, 64);
            const half4_t h4 = {static_cast<_Float16>(out0), static_cast<_Float16>(out1),
                                static_cast<_Float16>(out2), static_cast<_Float16>(out3)};
            *reinterpret_cast<half4_t*>(C + (gm0 + i * 16) * N + (gn0 + j * 16)) = h4;
        }
    }
}

void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "HCU tensors required");
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    const __half* a = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const __half* b = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());
    __half* c = reinterpret_cast<__half*>(C.data_ptr<at::Half>());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned int>(N / 256), static_cast<unsigned int>(M / 128));
    dim3 block(512);
    hipLaunchKernelGGL(mmac_2048_base_kernel, grid, block, 0, stream, a, b, c, M, K, N);
}
