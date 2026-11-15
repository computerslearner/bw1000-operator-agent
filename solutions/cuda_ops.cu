// 教学原创：FP32、连续内存；先看 docs/02_CUDA与PyTorch.md，再独立实现。
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void relu_kernel(const float* x, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    // ceildiv 会多启动一些线程，必须检查最后一块。
    if (i < n) y[i] = fmaxf(x[i], 0.0f);
}

__global__ void add_relu_kernel(const float* a, const float* b, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(a[i] + b[i], 0.0f);
}

__global__ void sum_rows_kernel(const float* x, float* y, int64_t cols) {
    extern __shared__ float partial[];
    int t = threadIdx.x;
    int64_t row = blockIdx.x;
    float local = 0;
    // 一行比线程数长时，每个线程累加多个元素。
    for (int64_t c = t; c < cols; c += blockDim.x) local += x[row * cols + c];
    partial[t] = local;
    __syncthreads();
    // block 是 2 的幂。每轮所有线程都到达同步点。
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) partial[t] += partial[t + step];
        __syncthreads();
    }
    if (t == 0) y[row] = partial[0];
}

__global__ void sum_serial_kernel(const float* x, float* y, int64_t rows, int64_t cols) {
    int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float s = 0;
    for (int64_t c = 0; c < cols; ++c) s += x[r * cols + c];
    y[r] = s;
}

void validate(torch::Tensor x, int block) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous(),
                "需要 CUDA、FP32、连续张量");
    TORCH_CHECK(block >= 32 && block <= 1024 && (block & (block - 1)) == 0,
                "block 必须为 32..1024 内的 2 的幂");
}

torch::Tensor relu(torch::Tensor x, int block) {
    validate(x, block);
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (x.numel()) {
        auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        relu_kernel<<<(x.numel() + block - 1) / block, block, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), x.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

torch::Tensor reduce_sum(torch::Tensor x, int block) {
    validate(x, block);
    TORCH_CHECK(x.dim() == 2, "需要二维输入");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty({x.size(0), 1}, x.options());
    if (x.size(0)) {
        auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        sum_rows_kernel<<<x.size(0), block, block * sizeof(float), stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), x.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

torch::Tensor reduce_sum_serial(torch::Tensor x, int block) {
    validate(x, block);
    TORCH_CHECK(x.dim() == 2, "需要二维输入");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty({x.size(0), 1}, x.options());
    if (x.size(0)) {
        auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        sum_serial_kernel<<<(x.size(0) + block - 1) / block, block, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), x.size(0), x.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

torch::Tensor add_relu(torch::Tensor a, torch::Tensor b, int block) {
    validate(a, block); validate(b, block);
    TORCH_CHECK(a.sizes() == b.sizes() && a.device() == b.device(), "两个输入必须同形、同设备");
    c10::cuda::CUDAGuard guard(a.device());
    auto y = torch::empty_like(a);
    if (a.numel()) {
        auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
        add_relu_kernel<<<(a.numel() + block - 1) / block, block, 0, stream>>>(
            a.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), a.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu", &relu);
    m.def("reduce_sum", &reduce_sum);
    m.def("reduce_sum_serial", &reduce_sum_serial);
    m.def("add_relu", &add_relu);
}
