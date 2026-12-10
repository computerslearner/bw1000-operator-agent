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
// 一个 Block 负责一行。
__global__ void reduce_sum_kernel(
    const float* x,
    float* y,
    int64_t cols
) {
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;

    // 本 Block 内所有线程共同使用。
    extern __shared__ float partial[];

    // 第一阶段：每个线程计算自己的部分和。
    float local = 0.0f;

    for (int64_t col = tid;
         col < cols;
         col += blockDim.x) {
        local += x[row * cols + col];
    }

    // 每个线程把自己的部分和放进共享内存。
    partial[tid] = local;

    // 等所有线程写完，再开始读取别人的部分和。
    __syncthreads();

    // 第二阶段：树形归约，每轮把有效部分和数量减半。
    for (int step = blockDim.x / 2;
         step > 0;
         step /= 2) {

        if (tid < step) {
            partial[tid] += partial[tid + step];
        }

        // 所有线程都必须执行这里的同步。
        __syncthreads();
    }

    // 第三阶段：线程0把这一行的最终结果写入输出。
    if (tid == 0) {
        y[row] = partial[0];
    }
}

// 优化候选：先在 warp 内用 shuffle 合并，再让每个 warp 只写一个值到共享内存。
// 与 reduce_sum 使用同一输出形状，专门用于比较“同步/共享内存归约阶段”。
__global__ void reduce_sum_warp_kernel(
    const float* x, float* y, int64_t cols
) {
    __shared__ float warp_values[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = (blockDim.x + 31) / 32;
    const int64_t row = blockIdx.x;
    float local = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        local += x[row * cols + col];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xffffffff, local, offset);
    }
    if (lane == 0) warp_values[warp] = local;
    __syncthreads();
    float total = tid < warps ? warp_values[tid] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, offset);
    }
    if (tid == 0) y[row] = total;
}

__global__ void add_relu_kernel(
    const float* a,
    const float* b,
    float* y,
    int64_t n
) {
    int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i < n) {
        float value = a[i] + b[i];
        y[i] = value > 0.0f ? value : 0.0f;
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

// CPU 上执行的包装函数，供 Python 调用。
torch::Tensor reduce_sum(torch::Tensor x, int block) {
    TORCH_CHECK(x.is_cuda(), "x 必须是 CUDA Tensor");
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat32,
        "x 必须是 float32"
    );
    TORCH_CHECK(x.is_contiguous(), "x 必须连续");
    TORCH_CHECK(x.dim() == 2, "x 必须是二维张量");

    TORCH_CHECK(
        block >= 32 && block <= 1024
        && (block & (block - 1)) == 0,
        "block 必须是 32..1024 内的 2 的幂"
    );

    c10::cuda::CUDAGuard guard(x.device());

    int64_t rows = x.size(0);
    int64_t cols = x.size(1);

    // 每一行对应一个输出值，保留第二个维度。
    auto y = torch::empty({rows, 1}, x.options());

    // 没有行时，不启动内核。
    if (rows == 0) {
        return y;
    }

    auto stream =
        c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

    reduce_sum_kernel<<<
        rows,
        block,
        block * sizeof(float),
        stream
    >>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        cols
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}

torch::Tensor reduce_sum_warp(torch::Tensor x, int block) {
    TORCH_CHECK(x.is_cuda(), "x 必须是 CUDA Tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x 必须是 float32");
    TORCH_CHECK(x.is_contiguous() && x.dim() == 2, "x 必须是连续二维张量");
    TORCH_CHECK(block >= 32 && block <= 1024 && (block & (block - 1)) == 0,
                "block 必须是 32..1024 内的 2 的幂");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    auto y = torch::empty({rows, 1}, x.options());
    if (rows == 0) return y;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    reduce_sum_warp_kernel<<<rows, block, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor add_relu(
    torch::Tensor a,
    torch::Tensor b,
    int block
) {
    TORCH_CHECK(
        a.is_cuda() && b.is_cuda(),
        "两个输入必须是CUDA张量"
    );
    TORCH_CHECK(
        a.scalar_type() == torch::kFloat32
        && b.scalar_type() == torch::kFloat32,
        "两个输入必须是float32"
    );
    TORCH_CHECK(
        a.is_contiguous() && b.is_contiguous(),
        "两个输入必须连续"
    );
    TORCH_CHECK(a.sizes() == b.sizes(), "两个输入必须同形，不支持广播");
    TORCH_CHECK(a.device() == b.device(), "两个输入必须在同一设备");

    TORCH_CHECK(
        block >= 32 && block <= 1024
        && (block & (block - 1)) == 0,
        "block必须是32..1024内的2的幂"
    );

    c10::cuda::CUDAGuard guard(a.device());

    auto y = torch::empty_like(a);
    int64_t n = a.numel();

    if (n == 0) {
        return y;
    }

    int64_t grid = (n + block - 1) / block;
    auto stream =
        c10::cuda::getCurrentCUDAStream(a.get_device()).stream();

    add_relu_kernel<<<grid, block, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        y.data_ptr<float>(),
        n
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}





// ③ 导出接口：让 Python 模块拥有 relu 函数。
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu", &relu);
    m.def("reduce_sum", &reduce_sum);
    m.def("reduce_sum_warp", &reduce_sum_warp);
    m.def("add_relu", &add_relu);
}
