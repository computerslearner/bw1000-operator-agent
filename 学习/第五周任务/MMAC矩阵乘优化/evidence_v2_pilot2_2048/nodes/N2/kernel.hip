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

// In-register 4x4 transpose of a v_mmac 16x16x16f16 accumulator fragment.
// lane (lane_r, g) with g = lane>>4 (within a 32-lane group) owns cols {g, g+4, g+8, g+12}.
// Index bits c = b2 b1 b0: source lane = (b1,b0), source slot = b2; target lane = b2, target slot = (b1,b0).
// Round1 (xor 16) moves b0 lane->slot, Round2 (xor 32) moves b1 lane->slot.
__device__ __forceinline__ half4_t mmac_frag_to_contig(float4_t v, int lane) {
    const int w = 32;  // gfx936 wave64 = two independent 32-lane groups
    const int g = (lane >> 4) & 1;
    const float p00 = __shfl_xor(v.x, 16, w);   // R1[L][0] = v[g]
    const float p01 = __shfl_xor(v.z, 16, w);   // R1[L][1] = v[g+8]
    const float p10 = __shfl_xor(v.y, 16, w);   // R1[L][2] = v[(g^1)+4]
    const float p11 = __shfl_xor(v.w, 16, w);   // R1[L][3] = v[(g^1)+12]
    const float q00 = __shfl_xor(p00, 32, w);   // -> v[4g]
    const float q01 = __shfl_xor(p01, 32, w);   // -> v[4g+1]
    const float q10 = __shfl_xor(p10, 32, w);   // -> v[4g+2]
    const float q11 = __shfl_xor(p11, 32, w);   // -> v[4g+3]
    const float a = g ? p01 : p00;
    const float b = g ? q01 : q00;
    const float c = g ? p11 : p10;
    const float d = g ? q11 : q10;
    half4_t h = {static_cast<_Float16>(a), static_cast<_Float16>(b),
                 static_cast<_Float16>(c), static_cast<_Float16>(d)};
    return h;
}

// 128x128x32, 256 threads (WM=2, WN=4 -> RM=4, RN=4). No C_epi LDS, no epilogue barriers.
__global__ __launch_bounds__(256)
void mmac_2048_g1_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int WM = 2, WN = 4, THREADS = 256, PANEL = 8;
    constexpr int RM = BM / (WM * 16); // 4
    constexpr int RN = BN / (WN * 16); // 4
    constexpr int A_STRIDE_H4 = BK / 4 + 1; // 9

    __shared__ __align__(16) half4_t A_lds[BM][A_STRIDE_H4];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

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
        // A tile: 128*32/8 = 512 uint4 -> 2 per thread
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int t = tid + rep * THREADS;
            const int r = (t * 8) / BK;
            const int c = (t * 8) % BK;
            const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));
            const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
            A_lds[r][(c >> 2) + 0] = hv[0];
            A_lds[r][(c >> 2) + 1] = hv[1];
        }
        // B tile: (32/4)*(128/4) = 256 4x4 tiles -> 1 per thread
        {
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

    // ---- Warp-shuffle epilogue: zero LDS, zero barriers, 64-bit coalesced stores ----
    const int g_r_base = m_base + warp_m * RM * 16 + lane_r;
    const int g_c_base = n_base + warp_n * RN * 16 + ((lane & 15) >> 4) * 0 + (lane & 3) * 4;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const half4_t h = mmac_frag_to_contig(acc[i][j], lane);
            const int gm = g_r_base + i * 16;
            const int gn = (n_base + warp_n * RN * 16 + j * 16) + (lane & 3) * 4;
            *reinterpret_cast<half4_t*>(C + gm * N + gn) = h;
        }
    }
    (void)g_c_base;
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
    dim3 grid(static_cast<unsigned int>(N / 128), static_cast<unsigned int>(M / 128));
    dim3 block(256);
    hipLaunchKernelGGL(mmac_2048_g1_kernel, grid, block, 0, stream, a, b, c, M, K, N);
}
