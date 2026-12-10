// 第四周个人学习（原表第4周）：BW1000 (gfx936) HIP 块内共享内存 ReduceSum 基线
// 对照原 5090 CUDA 课程源码 exercises/cuda_ops.cu::reduce_sum_kernel 迁移至 HCU/HIP。
// 关键硬件差异：BW1000 (gfx936) wavefront 宽度为 64（128 线程块 = 2 个 wave64 束），
// 共享内存位于 LDS，跨 wave 交换必须经过 __syncthreads() 屏障。

#include <hip/hip_runtime.h>
#include <cstdint>

// 1. 正确的块内共享内存树形归约基线（1 Block 负责 1 行）
extern "C" __global__ void reduce_sum_block_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t cols
) {
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;
    extern __shared__ float partial[];

    // 第一阶段：跨步读入并做线程局部累加（col < cols 自动保护非整除尾部，不越界；
    // 若某线程分配不到任何元素，local 保持 0.0f，等价于尾部安全补零）
    float local = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        local += x[row * cols + col];
    }

    // 写入块内共享内存（LDS），必须用 __syncthreads() 等块内全部 wave64 写完
    partial[tid] = local;
    __syncthreads();

    // 第二阶段：树形折半归约（每次将有效元素数减半）
    // 注意：__syncthreads() 必须放在 if (tid < step) 之外，确保块内非活跃线程也共同到达屏障
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) {
            partial[tid] += partial[tid + step];
        }
        __syncthreads();
    }

    // 第三阶段：线程 0 写回本行结果
    if (tid == 0) {
        y[row] = partial[0];
    }
}

// 2. 安全同步反例（仅教学演示，不会挂死设备）：去掉写 LDS 后的 __syncthreads()，
// 在 128 线程（2 个独立 wave64）下观察跨 wave 脏读风险
extern "C" __global__ void reduce_sum_nosync_demo_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t cols
) {
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;
    extern __shared__ float partial[];
    float local = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        local += x[row * cols + col];
    }
    partial[tid] = local;
    // 故意省略 __syncthreads()，直接跨 wave 读取 partial[tid + 64]
    if (tid < 64) {
        partial[tid] += partial[tid + 64];
    }
    __syncthreads();
    for (int step = 32; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
}

// 3. FP32 加法结合律实验：((1e8 + 1) + (-1e8)) vs ((1e8 + (-1e8)) + 1)
extern "C" __global__ void fp32_associativity_kernel(const float* __restrict__ x, float* __restrict__ out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float a = x[0], b = x[1], c = x[2];
        out[0] = __fadd_rn(__fadd_rn(a, b), c);
        out[1] = __fadd_rn(__fadd_rn(a, c), b);
    }
}

extern "C" int launch_reduce_sum_block(const float* x, float* y, int64_t rows, int64_t cols, int block_threads, hipStream_t stream) {
    dim3 grid((unsigned int)rows, 1, 1);
    dim3 block((unsigned int)block_threads, 1, 1);
    size_t smem = (size_t)block_threads * sizeof(float);
    hipLaunchKernelGGL(reduce_sum_block_kernel, grid, block, smem, stream, x, y, cols);
    return (int)hipGetLastError();
}

extern "C" int launch_reduce_sum_nosync_demo(const float* x, float* y, int64_t rows, int64_t cols, hipStream_t stream) {
    dim3 grid((unsigned int)rows, 1, 1);
    dim3 block(128, 1, 1);
    hipLaunchKernelGGL(reduce_sum_nosync_demo_kernel, grid, block, 128 * sizeof(float), stream, x, y, cols);
    return (int)hipGetLastError();
}

extern "C" int launch_fp32_assoc(const float* x, float* out, hipStream_t stream) {
    hipLaunchKernelGGL(fp32_associativity_kernel, dim3(1), dim3(1), 0, stream, x, out);
    return (int)hipGetLastError();
}
