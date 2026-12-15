#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using float4_t = float __attribute__((ext_vector_type(4)));
using float2_t = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int b_swizzle(int col) {
    return col ^ ((col >> 4) & 3);
}

// ---------------------------------------------------------------------------
// S2_narrow (M=64, K=1024, N=512) Split-K v_mmac kernel.
// BM=64, BN=32, BK=32, SPLIT_K=8  ->  grid = (N/BN=16, M/BM=1, SPLIT_K=8) = 128
// blocks on 80 CUs (vs 8 blocks in the baseline).  Each block walks only
// K/SPLIT_K = 128 of the K=1024 reduction and dumps FP32 partials to W.
// The inner MMA loop / LDS layout are inherited verbatim from N0 (BN: 64 -> 32).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void mmac_s2_splitk_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ W,
    int M, int K, int N
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    constexpr int WM = 2, WN = 2, THREADS = 256;
    constexpr int RM = BM / (WM * 16); // 2
    constexpr int RN = BN / (WN * 16); // 1
    constexpr int A_STRIDE_H4 = BK / 4 + 1; // 9

    __shared__ __align__(16) half4_t A_lds[BM][A_STRIDE_H4];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    const int bn = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;

    const int m_base = 0;            // M == BM == 64 -> single M tile
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    const int num_k = K / BK;
    const int k_begin = sk * (num_k / 8);   // 8 slices of 4 BK-steps
    const int k_end   = k_begin + (num_k / 8);

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int bk = k_begin; bk < k_end; ++bk) {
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
        // B: (32/4)*(32/4) = 64 4x4 tiles -> threads 0..63
        if (tid < 64) {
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
        for (int ki = 0; ki < BK / 16; ++ki) {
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

    // FP32 partial dump (simple scalar stores -- proven path, fixed in Gen 2).
    float* Wb = W + static_cast<size_t>(sk) * M * N;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gm = m_base + wm_base + i * 16;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int gn = n_base + (warp_n * RN + j) * 16 + lane_g;
            Wb[gm * N + gn + 0]  = acc[i][j][0];
            Wb[gm * N + gn + 4]  = acc[i][j][1];
            Wb[gm * N + gn + 8]  = acc[i][j][2];
            Wb[gm * N + gn + 12] = acc[i][j][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: W[8][64][512] (FP32) -> C[64][512] (FP16).  2048 threads total.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void mmac_s2_reduce_kernel(const float* __restrict__ W, __half* __restrict__ C, int total) {
    const int idx4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n4 = total >> 2;
    if (idx4 >= n4) return;
    const float4_t* w4 = reinterpret_cast<const float4_t*>(W) + idx4;
    float4_t s = w4[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        const float4_t v = w4[k * (n4 >> 0)];
        s = {s[0] + v[0], s[1] + v[1], s[2] + v[2], s[3] + v[3]};
    }
    half4_t h = {static_cast<_Float16>(s[0]), static_cast<_Float16>(s[1]),
                 static_cast<_Float16>(s[2]), static_cast<_Float16>(s[3])};
    reinterpret_cast<half4_t*>(C)[idx4] = h;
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

    static torch::Tensor ws;
    const int64_t need = static_cast<int64_t>(8) * M * N;
    if (!ws.defined() || ws.numel() < need) {
        ws = torch::empty({need}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    }
    float* w = ws.data_ptr<float>();

    hipLaunchKernelGGL(mmac_s2_splitk_kernel, dim3(N / 32, M / 64, 8), dim3(256), 0, stream, a, b, w, M, K, N);
    hipLaunchKernelGGL(mmac_s2_reduce_kernel, dim3((M * N / 4 + 255) / 256), dim3(256), 0, stream, w, c, M * N);
}