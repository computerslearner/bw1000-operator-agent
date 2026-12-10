// 第 2、4、6 课作业。从给定接口开始，自己写内核、参数检查和调用包装。
// 导出 relu(x, block)、reduce_sum(x, block)、add_relu(a, b, block)。
// 第 2 课只需要 relu；后续逐步增加函数，不用提前读完整答案。
// 测试默认编译本文件，不会切换到 solutions。

#include <torch/extension.h>
#include <cuda_runtime.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

// ① GPU 内核：处理显存中的数据。
__global__ void relu_kernel(
    const float* x,
    float* y,
    int64_t n
) {
    int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i < n) {
        y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}

// ② C++ 包装函数：在 CPU 上执行，供 Python 调用。
torch::Tensor relu(torch::Tensor x, int block) {
    TORCH_CHECK(x.is_cuda(), "x 必须是 CUDA Tensor");
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat32,
        "x 必须是 float32"
    );
    TORCH_CHECK(x.is_contiguous(), "x 必须连续");

    TORCH_CHECK(
        block >= 32 && block <= 1024
        && (block & (block - 1)) == 0,
        "block 必须是 32..1024 内的 2 的幂"
    );

    // 在输入所在的 GPU 上分配输出并启动内核。
    c10::cuda::CUDAGuard guard(x.device());

    auto y = torch::empty_like(x);
    int64_t n = x.numel();

    // 空 Tensor 不需要启动内核。
    if (n == 0) {
        return y;
    }

    int64_t grid = (n + block - 1) / block;

    auto stream =
        c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

    relu_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        n
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}

// ③ 导出接口：让 Python 模块拥有 relu 函数。
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu", &relu);
}