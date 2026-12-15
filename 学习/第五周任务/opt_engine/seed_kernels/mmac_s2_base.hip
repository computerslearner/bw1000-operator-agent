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

// Baseline 64x64x32 FP16->FP32->FP16 v_mmac kernel (256 threads = 2x2 warps).
// On S2_narrow (64x1024x512), launches only (512/64)*(64/64) = 8 blocks on 80 CUs!
__global__ __launch_bounds__(256)
void mmac_s2_base_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int WM = 2, WN = 2, THREADS = 256;
    constexpr int RM = BM / (WM * 16); // 2
    constexpr int RN = BN / (WN * 16); // 2
    constexpr int A_STRIDE_H4 = BK / 4 + 1; // 9

    __shared__ __align__(16) half4_t A_lds[BM][A_STRIDE_H4];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    const int bn = static_cast<int>(blockIdx.x);
    const int bm = static_cast<int>(blockIdx.y);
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
        // A: 64*32/8 = 256 uint4 -> 1 per thread
        {
            const int r = (tid * 8) / BK;
            const int c = (tid * 8) % BK;
            const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));
            const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
            A_lds[r][(c >> 2) + 0] = hv[0];
            A_lds[r][(c >> 2) + 1] = hv[1];
        }
        // B: (32/4)*(64/4) = 128 4x4 tiles
        if (tid < 128) {
            const int k4 = tid / (BN / 4);
            const int col0 = (tid % (BN / 4)) * 4;
            const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 0) * N + (n_base + col0));
            const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 1) * N + (n_base + col0));
            const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 2) * N + (n_base + col0));
            const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 3) * N + (n_base + col0));
            B_lds[k4][b_swizzle(col0 + 0)] = {r0[0], r1[0], r2[0], r3[0]};
            B_lds[k4][b_swizzle(col0 + 1)] = {r0[1], r1[1], r2[1], r3[1]};
            B_lds[k4][b_swizzle(col0 + 2)] = {r0[2], r1[2], r2[2], r3[2]};
            B_lds[k4][b_swizzle(col0 + 3)] = {r0[3], r1[3], r2[3], r3[3]};
        }
        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k4_lds = ki * 4 + lane_g;
            half4_t a_frag[RM];
            half4_t b_frag[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_frag[i] = A_lds[wm_base + i * 16][k4_lds];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_frag[j] = B_lds[k4_lds][b_swizzle(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gm = m_base + wm_base + i * 16;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int gn = n_base + (warp_n * RN + j) * 16 + lane_g;
            C[gm * N + gn + 0] = __float2half(acc[i][j][0]);
            C[gm * N + gn + 4] = __float2half(acc[i][j][1]);
            C[gm * N + gn + 8] = __float2half(acc[i][j][2]);
            C[gm * N + gn + 12] = __float2half(acc[i][j][3]);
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
    dim3 grid(static_cast<unsigned int>(N / 64), static_cast<unsigned int>(M / 64));
    dim3 block(256);
    hipLaunchKernelGGL(mmac_s2_base_kernel, grid, block, 0, stream, a, b, c, M, K, N);
}
