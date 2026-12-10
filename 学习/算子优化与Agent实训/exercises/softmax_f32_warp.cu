// OP03/F32-v1 candidate: only change max/sum reduction organization.
// Three input-read passes and two exp passes remain as in the baseline.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float softmax_warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    return value;
}

__device__ __forceinline__ float softmax_warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__global__ void softmax_f32_warp_kernel(const float* x, float* y, int64_t cols) {
    // Distinct buffers avoid overwriting a maximum before another warp reads it.
    __shared__ float maxima[32];
    __shared__ float sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * cols;

    float maximum = -INFINITY;
    for (int64_t col = tid; col < cols; col += blockDim.x)
        maximum = fmaxf(maximum, x[row_offset + col]);
    maximum = softmax_warp_max(maximum);
    if (lane == 0) maxima[warp] = maximum;
    __syncthreads();
    float row_max = tid < warps ? maxima[tid] : -INFINITY;
    row_max = softmax_warp_max(row_max);
    if (tid == 0) maxima[0] = row_max;
    __syncthreads();
    row_max = maxima[0];

    float sum = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x)
        sum += expf(x[row_offset + col] - row_max);
    sum = softmax_warp_sum(sum);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    float row_sum = tid < warps ? sums[tid] : 0.0f;
    row_sum = softmax_warp_sum(row_sum);
    if (tid == 0) sums[0] = row_sum;
    __syncthreads();
    const float inverse_sum = 1.0f / sums[0];
    for (int64_t col = tid; col < cols; col += blockDim.x)
        y[row_offset + col] = expf(x[row_offset + col] - row_max) * inverse_sum;
}

torch::Tensor softmax_f32_warp(torch::Tensor x, int block) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "x must be CUDA FP32");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.size(0) > 0 && x.size(1) > 0,
                "x must be a nonempty contiguous matrix");
    TORCH_CHECK(x.size(0) <= 2147483647LL, "rows exceed grid.x limit");
    TORCH_CHECK(block >= 32 && block <= 1024 && (block & (block - 1)) == 0,
                "block must be a power of two in 32..1024");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    softmax_f32_warp_kernel<<<x.size(0), block, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("softmax_f32_warp", &softmax_f32_warp);
}
