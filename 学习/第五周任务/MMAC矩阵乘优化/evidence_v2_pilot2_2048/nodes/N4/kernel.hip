#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using float4_t = float __attribute__((ext_vector_type(4)));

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

// A_lds: [BM/2][16] half4_t  (two A rows packed per 128B = 32 banks).
// phys = (k4 ^ ((r>>1)&7)) & ~1 | (r&1)  -> 16B aligned (keeps bit0 of k4^rot) + row parity.
__device__ __forceinline__ int a_phys(int r, int k4) {
    return ((k4 ^ ((r >> 1) & 3)) & ~1) | (r & 1);
}
// B_lds: [BK/4][BN] half4_t, row k4 XORed by (k4&3) so the 4 write rows use 4 rotations.
__device__ __forceinline__ int b_phys(int k4, int col) {
    return col ^ ((k4 & 3) << 1);
}

// 128x128x32, 256 threads (WM=2, WN=4 -> RM=4, RN=4), 256 blocks = 3.2 waves / 80 CU.
__global__ __launch_bounds__(256)
void mmac_2048_g2_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int WM = 2, WN = 4, THREADS = 256, PANEL = 8;
    constexpr int RM = BM / (WM * 16); // 4
    constexpr int RN = BN / (WN * 16); // 4

    union SharedStorage {
        struct {
            __align__(16) half4_t A_lds[BM / 2][16];
            __align__(16) half4_t B_lds[BK / 4][BN];
        } ab;
        __align__(16) _Float16 C_epi[WM * 16][BN];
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
        // ---- A: 128*32 halves = 512 uint4 -> 2 per thread, 16B aligned swizzled ds_write_b128
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int t = tid + rep * THREADS;
            const int r = (t * 8) / BK;
            const int c = (t * 8) % BK;
            const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));
            *reinterpret_cast<uint4*>(&smem.ab.A_lds[r >> 1][a_phys(r, c >> 2)]) = v;
        }
        // ---- B: (32/4)*(128/4) = 256 4x4 tiles -> 1 per thread, transposed into LDS
        {
            const int k4 = tid / (BN / 4);
            const int col0 = (tid % (BN / 4)) * 4;
            const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 0) * N + (n_base + col0));
            const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 1) * N + (n_base + col0));
            const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 2) * N + (n_base + col0));
            const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 3) * N + (n_base + col0));
            const int p0 = b_phys(k4, col0);
            smem.ab.B_lds[k4][p0 + 0] = {r0[0], r1[0], r2[0], r3[0]};
            smem.ab.B_lds[k4][p0 + 1] = {r0[1], r1[1], r2[1], r3[1]};
            smem.ab.B_lds[k4][p0 + 2] = {r0[2], r1[2], r2[2], r3[2]};
            smem.ab.B_lds[k4][p0 + 3] = {r0[3], r1[3], r2[3], r3[3]};
        }
        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k4_lds = ki * 4 + lane_g;
            half4_t a_frag[RM];
            half4_t b_frag[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_frag[i] = smem.ab.A_lds[(wm_base + i * 16) >> 1][a_phys(wm_base + i * 16, k4_lds)];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_frag[j] = smem.ab.B_lds[k4_lds][b_phys(k4_lds, wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

    // ---- proven LDS-staged epilogue with 16B stores ----
    constexpr int C_EPI_VECS = (WM * 16 * BN) / 8;
    const int sm_r = warp_m * 16 + lane_r;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int sm_c = (warp_n * RN + j) * 16 + lane_g;
            smem.C_epi[sm_r][sm_c + 0] = static_cast<_Float16>(acc[i][j][0]);
            smem.C_epi[sm_r][sm_c + 4] = static_cast<_Float16>(acc[i][j][1]);
            smem.C_epi[sm_r][sm_c + 8] = static_cast<_Float16>(acc[i][j][2]);
            smem.C_epi[sm_r][sm_c + 12] = static_cast<_Float16>(acc[i][j][3]);
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < C_EPI_VECS; idx += THREADS) {
            const int r_loc = (idx * 8) / BN;
            const int c_loc = (idx * 8) % BN;
            const int wm_idx = r_loc >> 4;
            const int r_in_w = r_loc & 15;
            const int gm = m_base + (wm_idx * RM + i) * 16 + r_in_w;
            *reinterpret_cast<uint4*>(C + gm * N + (n_base + c_loc)) =
                *reinterpret_cast<const uint4*>(&smem.C_epi[r_loc][c_loc]);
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
    dim3 grid(static_cast<unsigned int>(N / 128), static_cast<unsigned int>(M / 128));
    dim3 block(256);
    hipLaunchKernelGGL(mmac_2048_g2_kernel, grid, block, 0, stream, a, b, c, M, K, N);
}
