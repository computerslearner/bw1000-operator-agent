### R05
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int LANES>
__device__ __forceinline__ float wave64_sub_reduce_sum(float val) {
    if constexpr (LANES >= 64) {
        val += __shfl_xor(val, 32, 64);
    }
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_multirow_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    constexpr int SLOTS_PER_BLOCK = BLOCK_THREADS / LANES_PER_ROW;
    constexpr int ROWS_PER_BLOCK = SLOTS_PER_BLOCK * ROWS_PER_WAVE;

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = tid / LANES_PER_ROW;
    const int lane = tid & (LANES_PER_ROW - 1);
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + static_cast<int64_t>(slot) * ROWS_PER_WAVE;
    if (row_base >= m) return;

    const bool fast_aligned =
        USE_VEC4 &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((n & 3) == 0) &&
        (n <= static_cast<int64_t>(LANES_PER_ROW) * 4);

    if (fast_aligned) {
        const int64_t vec_n = n >> 2;
        const bool active_lane = (lane < vec_n);
        float4 prefetched[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (active_lane && row < m) {
                const float4* __restrict__ vptr = reinterpret_cast<const float4*>(X + row * n);
                prefetched[r] = vptr[lane];
            } else {
                prefetched[r] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (row < m) {
                const float4 v = prefetched[r];
                float sum = (v.x + v.y) + (v.z + v.w);
                sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
                if (lane == 0) {
                    Y[row] = sum;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int64_t row = row_base + r;
        if (row >= m) break;
        const float* __restrict__ row_ptr = X + row * n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        if constexpr (USE_VEC4) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
            const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
            const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
            const int64_t safe_lead = (lead < n) ? lead : n;
            if (lane < safe_lead) {
                acc0 += row_ptr[lane];
            }
            const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
            const int64_t rem = n - safe_lead;
            const int64_t vec_count = rem >> 2;
            const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);
            for (int64_t i = lane; i < vec_count; i += LANES_PER_ROW) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
            const int64_t tail_start = safe_lead + (vec_count << 2);
            const int64_t tail_idx = tail_start + lane;
            if (tail_idx < n) {
                acc0 += row_ptr[tail_idx];
            }
        } else {
            for (int64_t col = lane; col < n; col += LANES_PER_ROW) {
                acc0 += row_ptr[col];
            }
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
        if (lane == 0) {
            Y[row] = sum;
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= m) return;

    const float* __restrict__ row_ptr = X + row * n;
    const int tid = static_cast<int>(threadIdx.x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if constexpr (USE_VEC4) {
        // Peel leading scalar elements until 16-byte aligned for legal float4 loads
        const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
        const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
        const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
        const int64_t safe_lead = (lead < n) ? lead : n;

        if (tid < safe_lead) {
            acc0 += row_ptr[tid];
        }

        const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
        const int64_t rem = n - safe_lead;
        const int64_t vec_count = rem >> 2;
        const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

        if constexpr (UNROLL_VEC4 == 1) {
            for (int64_t i = tid; i < vec_count; i += BLOCK_THREADS) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        } else {
            const int64_t stride = static_cast<int64_t>(BLOCK_THREADS) * UNROLL_VEC4;
            int64_t base = tid;
            const int64_t limit = vec_count - (stride - BLOCK_THREADS);
            for (; base < limit; base += stride) {
                #pragma unroll
                for (int u = 0; u < UNROLL_VEC4; ++u) {
                    const float4 v = vec_ptr[base + static_cast<int64_t>(u) * BLOCK_THREADS];
                    acc0 += v.x;
                    acc1 += v.y;
                    acc2 += v.z;
                    acc3 += v.w;
                }
            }
            for (; base < vec_count; base += BLOCK_THREADS) {
                const float4 v = vec_ptr[base];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        }

        const int64_t tail_start = safe_lead + (vec_count << 2);
        const int64_t tail_idx = tail_start + tid;
        if (tail_idx < n) {
            acc0 += row_ptr[tail_idx];
        }
    } else {
        for (int64_t col = tid; col < n; col += BLOCK_THREADS) {
            acc0 += row_ptr[col];
        }
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    sum = wave64_reduce_sum(sum);

    if constexpr (BLOCK_THREADS <= 64) {
        if (tid == 0) {
            Y[row] = sum;
        }
    } else {
        constexpr int NUM_WAVES = BLOCK_THREADS / 64;
        __shared__ float smem[NUM_WAVES];
        const int lane = tid & 63;
        const int wid = tid >> 6;
        if (lane == 0) {
            smem[wid] = sum;
        }
        __syncthreads();
        if (wid == 0) {
            float wval = (lane < NUM_WAVES) ? smem[lane] : 0.0f;
            wval = wave64_reduce_sum(wval);
            if (lane == 0) {
                Y[row] = wval;
            }
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
inline void launch_cfg(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    dim3 grid(static_cast<unsigned int>(m));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_kernel<BLOCK_THREADS, UNROLL_VEC4, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
inline void launch_multirow(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / LANES_PER_ROW) * ROWS_PER_WAVE;
    const int64_t blocks = (m + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(static_cast<unsigned int>(blocks));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_multirow_kernel<BLOCK_THREADS, LANES_PER_ROW, ROWS_PER_WAVE, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

}  // namespace

void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA/HCU tensors");
    TORCH_CHECK(X.scalar_type() == torch::kFloat32 && Y.scalar_type() == torch::kFloat32, "FP32 required");
    TORCH_CHECK(X.is_contiguous() && Y.is_contiguous(), "Contiguous tensors required");
    const int64_t m = X.size(0);
    const int64_t n = X.size(1);
    const float* x_ptr = X.data_ptr<float>();
    float* y_ptr = Y.data_ptr<float>();
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n <= 512) {
        constexpr int SUBWAVE_ROWS_PER_BLOCK = (256 / 32) * 2;
        constexpr int WAVE_ROWS_PER_BLOCK = (256 / 64) * 4;
        if (n <= 128 && m >= static_cast<int64_t>(64) * SUBWAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 32, 2, true>(x_ptr, y_ptr, m, n, stream);
        } else if (m >= static_cast<int64_t>(64) * WAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 64, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<64, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else if (m < 64) {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<512, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    }
}

### R06
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int LANES>
__device__ __forceinline__ float wave64_sub_reduce_sum(float val) {
    if constexpr (LANES >= 64) {
        val += __shfl_xor(val, 32, 64);
    }
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_multirow_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    constexpr int SLOTS_PER_BLOCK = BLOCK_THREADS / LANES_PER_ROW;
    constexpr int ROWS_PER_BLOCK = SLOTS_PER_BLOCK * ROWS_PER_WAVE;

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = tid / LANES_PER_ROW;
    const int lane = tid & (LANES_PER_ROW - 1);
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + static_cast<int64_t>(slot) * ROWS_PER_WAVE;
    if (row_base >= m) return;

    const bool fast_aligned =
        USE_VEC4 &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((n & 3) == 0) &&
        (n <= static_cast<int64_t>(LANES_PER_ROW) * 4);

    if (fast_aligned) {
        const int64_t vec_n = n >> 2;
        const bool active_lane = (lane < vec_n);
        float4 prefetched[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (active_lane && row < m) {
                const float4* __restrict__ vptr = reinterpret_cast<const float4*>(X + row * n);
                prefetched[r] = vptr[lane];
            } else {
                prefetched[r] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (row < m) {
                const float4 v = prefetched[r];
                float sum = (v.x + v.y) + (v.z + v.w);
                sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
                if (lane == 0) {
                    Y[row] = sum;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int64_t row = row_base + r;
        if (row >= m) break;
        const float* __restrict__ row_ptr = X + row * n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        if constexpr (USE_VEC4) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
            const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
            const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
            const int64_t safe_lead = (lead < n) ? lead : n;
            if (lane < safe_lead) {
                acc0 += row_ptr[lane];
            }
            const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
            const int64_t rem = n - safe_lead;
            const int64_t vec_count = rem >> 2;
            const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);
            for (int64_t i = lane; i < vec_count; i += LANES_PER_ROW) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
            const int64_t tail_start = safe_lead + (vec_count << 2);
            const int64_t tail_idx = tail_start + lane;
            if (tail_idx < n) {
                acc0 += row_ptr[tail_idx];
            }
        } else {
            for (int64_t col = lane; col < n; col += LANES_PER_ROW) {
                acc0 += row_ptr[col];
            }
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
        if (lane == 0) {
            Y[row] = sum;
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= m) return;

    const float* __restrict__ row_ptr = X + row * n;
    const int tid = static_cast<int>(threadIdx.x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if constexpr (USE_VEC4) {
        // Peel leading scalar elements until 16-byte aligned for legal float4 loads
        const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
        const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
        const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
        const int64_t safe_lead = (lead < n) ? lead : n;

        if (tid < safe_lead) {
            acc0 += row_ptr[tid];
        }

        const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
        const int64_t rem = n - safe_lead;
        const int64_t vec_count = rem >> 2;
        const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

        if constexpr (UNROLL_VEC4 == 1) {
            for (int64_t i = tid; i < vec_count; i += BLOCK_THREADS) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        } else {
            const int64_t stride = static_cast<int64_t>(BLOCK_THREADS) * UNROLL_VEC4;
            int64_t base = tid;
            const int64_t limit = vec_count - (stride - BLOCK_THREADS);
            for (; base < limit; base += stride) {
                #pragma unroll
                for (int u = 0; u < UNROLL_VEC4; ++u) {
                    const float4 v = vec_ptr[base + static_cast<int64_t>(u) * BLOCK_THREADS];
                    acc0 += v.x;
                    acc1 += v.y;
                    acc2 += v.z;
                    acc3 += v.w;
                }
            }
            for (; base < vec_count; base += BLOCK_THREADS) {
                const float4 v = vec_ptr[base];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        }

        const int64_t tail_start = safe_lead + (vec_count << 2);
        const int64_t tail_idx = tail_start + tid;
        if (tail_idx < n) {
            acc0 += row_ptr[tail_idx];
        }
    } else {
        for (int64_t col = tid; col < n; col += BLOCK_THREADS) {
            acc0 += row_ptr[col];
        }
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    sum = wave64_reduce_sum(sum);

    if constexpr (BLOCK_THREADS <= 64) {
        if (tid == 0) {
            Y[row] = sum;
        }
    } else {
        constexpr int NUM_WAVES = BLOCK_THREADS / 64;
        __shared__ float smem[NUM_WAVES];
        const int lane = tid & 63;
        const int wid = tid >> 6;
        if (lane == 0) {
            smem[wid] = sum;
        }
        __syncthreads();
        if (wid == 0) {
            float wval = (lane < NUM_WAVES) ? smem[lane] : 0.0f;
            wval = wave64_reduce_sum(wval);
            if (lane == 0) {
                Y[row] = wval;
            }
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
inline void launch_cfg(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    dim3 grid(static_cast<unsigned int>(m));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_kernel<BLOCK_THREADS, UNROLL_VEC4, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
inline void launch_multirow(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / LANES_PER_ROW) * ROWS_PER_WAVE;
    const int64_t blocks = (m + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(static_cast<unsigned int>(blocks));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_multirow_kernel<BLOCK_THREADS, LANES_PER_ROW, ROWS_PER_WAVE, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

}  // namespace

void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA/HCU tensors");
    TORCH_CHECK(X.scalar_type() == torch::kFloat32 && Y.scalar_type() == torch::kFloat32, "FP32 required");
    TORCH_CHECK(X.is_contiguous() && Y.is_contiguous(), "Contiguous tensors required");
    const int64_t m = X.size(0);
    const int64_t n = X.size(1);
    const float* x_ptr = X.data_ptr<float>();
    float* y_ptr = Y.data_ptr<float>();
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n <= 512) {
        constexpr int SUBWAVE_ROWS_PER_BLOCK = (256 / 32) * 2;
        constexpr int WAVE_ROWS_PER_BLOCK = (256 / 64) * 4;
        if (n <= 128 && m >= static_cast<int64_t>(64) * SUBWAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 32, 2, true>(x_ptr, y_ptr, m, n, stream);
        } else if (m >= static_cast<int64_t>(64) * WAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 64, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<64, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else if (m < 64) {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<512, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    }
}

### R07
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float wave64_reduce_sum(float val) {
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int LANES>
__device__ __forceinline__ float wave64_sub_reduce_sum(float val) {
    if constexpr (LANES >= 64) {
        val += __shfl_xor(val, 32, 64);
    }
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_multirow_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    constexpr int SLOTS_PER_BLOCK = BLOCK_THREADS / LANES_PER_ROW;
    constexpr int ROWS_PER_BLOCK = SLOTS_PER_BLOCK * ROWS_PER_WAVE;

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = tid / LANES_PER_ROW;
    const int lane = tid & (LANES_PER_ROW - 1);
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + static_cast<int64_t>(slot) * ROWS_PER_WAVE;
    if (row_base >= m) return;

    const bool fast_aligned =
        USE_VEC4 &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((n & 3) == 0) &&
        (n <= static_cast<int64_t>(LANES_PER_ROW) * 4);

    if (fast_aligned) {
        const int64_t vec_n = n >> 2;
        const bool active_lane = (lane < vec_n);
        float4 prefetched[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (active_lane && row < m) {
                const float4* __restrict__ vptr = reinterpret_cast<const float4*>(X + row * n);
                prefetched[r] = vptr[lane];
            } else {
                prefetched[r] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int64_t row = row_base + r;
            if (row < m) {
                const float4 v = prefetched[r];
                float sum = (v.x + v.y) + (v.z + v.w);
                sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
                if (lane == 0) {
                    Y[row] = sum;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int64_t row = row_base + r;
        if (row >= m) break;
        const float* __restrict__ row_ptr = X + row * n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        if constexpr (USE_VEC4) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
            const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
            const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
            const int64_t safe_lead = (lead < n) ? lead : n;
            if (lane < safe_lead) {
                acc0 += row_ptr[lane];
            }
            const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
            const int64_t rem = n - safe_lead;
            const int64_t vec_count = rem >> 2;
            const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);
            for (int64_t i = lane; i < vec_count; i += LANES_PER_ROW) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
            const int64_t tail_start = safe_lead + (vec_count << 2);
            const int64_t tail_idx = tail_start + lane;
            if (tail_idx < n) {
                acc0 += row_ptr[tail_idx];
            }
        } else {
            for (int64_t col = lane; col < n; col += LANES_PER_ROW) {
                acc0 += row_ptr[col];
            }
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
        if (lane == 0) {
            Y[row] = sum;
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= m) return;

    const float* __restrict__ row_ptr = X + row * n;
    const int tid = static_cast<int>(threadIdx.x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if constexpr (USE_VEC4) {
        // Peel leading scalar elements until 16-byte aligned for legal float4 loads
        const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
        const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
        const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
        const int64_t safe_lead = (lead < n) ? lead : n;

        if (tid < safe_lead) {
            acc0 += row_ptr[tid];
        }

        const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
        const int64_t rem = n - safe_lead;
        const int64_t vec_count = rem >> 2;
        const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

        if constexpr (UNROLL_VEC4 == 1) {
            for (int64_t i = tid; i < vec_count; i += BLOCK_THREADS) {
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        } else {
            const int64_t stride = static_cast<int64_t>(BLOCK_THREADS) * UNROLL_VEC4;
            int64_t base = tid;
            const int64_t limit = vec_count - (stride - BLOCK_THREADS);
            for (; base < limit; base += stride) {
                #pragma unroll
                for (int u = 0; u < UNROLL_VEC4; ++u) {
                    const float4 v = vec_ptr[base + static_cast<int64_t>(u) * BLOCK_THREADS];
                    acc0 += v.x;
                    acc1 += v.y;
                    acc2 += v.z;
                    acc3 += v.w;
                }
            }
            for (; base < vec_count; base += BLOCK_THREADS) {
                const float4 v = vec_ptr[base];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }
        }

        const int64_t tail_start = safe_lead + (vec_count << 2);
        const int64_t tail_idx = tail_start + tid;
        if (tail_idx < n) {
            acc0 += row_ptr[tail_idx];
        }
    } else {
        for (int64_t col = tid; col < n; col += BLOCK_THREADS) {
            acc0 += row_ptr[col];
        }
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    sum = wave64_reduce_sum(sum);

    if constexpr (BLOCK_THREADS <= 64) {
        if (tid == 0) {
            Y[row] = sum;
        }
    } else {
        constexpr int NUM_WAVES = BLOCK_THREADS / 64;
        __shared__ float smem[NUM_WAVES];
        const int lane = tid & 63;
        const int wid = tid >> 6;
        if (lane == 0) {
            smem[wid] = sum;
        }
        __syncthreads();
        if (wid == 0) {
            float wval = (lane < NUM_WAVES) ? smem[lane] : 0.0f;
            wval = wave64_reduce_sum(wval);
            if (lane == 0) {
                Y[row] = wval;
            }
        }
    }
}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
inline void launch_cfg(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    dim3 grid(static_cast<unsigned int>(m));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_kernel<BLOCK_THREADS, UNROLL_VEC4, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
inline void launch_multirow(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / LANES_PER_ROW) * ROWS_PER_WAVE;
    const int64_t blocks = (m + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(static_cast<unsigned int>(blocks));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_multirow_kernel<BLOCK_THREADS, LANES_PER_ROW, ROWS_PER_WAVE, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}

}  // namespace

void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA/HCU tensors");
    TORCH_CHECK(X.scalar_type() == torch::kFloat32 && Y.scalar_type() == torch::kFloat32, "FP32 required");
    TORCH_CHECK(X.is_contiguous() && Y.is_contiguous(), "Contiguous tensors required");
    const int64_t m = X.size(0);
    const int64_t n = X.size(1);
    const float* x_ptr = X.data_ptr<float>();
    float* y_ptr = Y.data_ptr<float>();
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n <= 512) {
        constexpr int SUBWAVE_ROWS_PER_BLOCK = (256 / 32) * 2;
        constexpr int WAVE_ROWS_PER_BLOCK = (256 / 64) * 4;
        if (n <= 128 && m >= static_cast<int64_t>(64) * SUBWAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 32, 2, true>(x_ptr, y_ptr, m, n, stream);
        } else if (m >= static_cast<int64_t>(64) * WAVE_ROWS_PER_BLOCK) {
            launch_multirow<256, 64, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<64, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else if (m < 64) {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    } else {
        if (n >= 8192) {
            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);
        } else {
            launch_cfg<512, 4, true>(x_ptr, y_ptr, m, n, stream);
        }
    }
}
