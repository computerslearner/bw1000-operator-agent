// OP02 FP32: one row is split across 2/4 blocks, then merged on the same stream.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__device__ float reduce_split_tree(float value, float* shared) {
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step) shared[tid] += shared[tid + step];
        __syncthreads();
    }
    return shared[0];
}

__global__ void reduce_split_partial_kernel(const float* x, float* partial,
                                          int64_t cols, int splits) {
    const int64_t row = blockIdx.x / splits;
    const int part = blockIdx.x % splits;
    const int64_t chunk = (cols - 1) / splits + 1;
    const int64_t begin = part * chunk;
    const int64_t end = begin + chunk < cols ? begin + chunk : cols;
    float value = 0.f;
    for (int64_t col = begin + threadIdx.x; col < end; col += blockDim.x)
        value += x[row * cols + col];
    __shared__ float shared[256];
    const float sum = reduce_split_tree(value, shared);
    if (threadIdx.x == 0) partial[row * splits + part] = sum;
}

__global__ void reduce_split_merge_kernel(const float* partial, float* y, int splits) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    float value = tid < splits ? partial[row * splits + tid] : 0.f;
    __shared__ float shared[256];
    const float sum = reduce_split_tree(value, shared);
    if (tid == 0) y[row] = sum;
}

std::vector<torch::Tensor> reduce_sum_split_stages(torch::Tensor x, int block, int splits) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat, "x must be CUDA FP32");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous matrix");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0, "empty matrices are outside this task");
    TORCH_CHECK(block == 256, "this experiment fixes block=256");
    TORCH_CHECK(splits == 2 || splits == 4, "splits must be 2 or 4");
    TORCH_CHECK(x.size(0) <= 2147483647LL / splits, "grid.x exceeds teaching limit");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t rows = x.size(0), cols = x.size(1);
    auto partial = torch::empty({rows, splits}, x.options());
    auto y = torch::empty({rows, 1}, x.options());
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    reduce_split_partial_kernel<<<rows * splits, block, 0, stream>>>(
        x.data_ptr<float>(), partial.data_ptr<float>(), cols, splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_split_merge_kernel<<<rows, block, 0, stream>>>(partial.data_ptr<float>(), y.data_ptr<float>(), splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {partial, y};
}

torch::Tensor reduce_sum_split(torch::Tensor x, int block, int splits) {
    return reduce_sum_split_stages(x, block, splits).back();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_sum_split", &reduce_sum_split);
    m.def("reduce_sum_split_stages", &reduce_sum_split_stages);
}
