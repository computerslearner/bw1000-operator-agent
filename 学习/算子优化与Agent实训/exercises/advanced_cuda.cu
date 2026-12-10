// 五组基础任务中的 Softmax、RMSNorm、MatMul 起步 CUDA 实现。
// 输入连续、二维、FP16。中间归约和 MatMul 累加使用 FP32，输出保持 FP16。
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}

__global__ void softmax_kernel(
    const half* x, half* y, int64_t rows, int64_t cols
) {
    // 学习 S01：先只看线程映射与 local_max；逐项入口见 week5_matmul_profile/手动实践手册.md。
    extern __shared__ float shared[];
    float* max_values = shared;
    float* sum_values = shared + blockDim.x;
    int t = threadIdx.x;
    int64_t row = blockIdx.x;
    if (row >= rows) return;

    // 一个 block 负责一行；线程 t 读取 t, t+blockDim.x, ... 列。
    // 例如 cols=1024、block=256：线程0读取0/256/512/768，线程1读取1/257/513/769。
    // 没读到任何列的线程保留 -INFINITY，作为 max 归约的中性值。
    float local_max = -INFINITY;
    for (int64_t col = t; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, __half2float(x[row * cols + col]));
    }
    max_values[t] = local_max;  // 这里只是本线程的局部最大值，还不是整行最大值。
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) max_values[t] = fmaxf(max_values[t], max_values[t + step]);
        __syncthreads();
    }
    float row_max = max_values[0];  // 完成共享内存树归约后，才得到整行最大值。

    float local_sum = 0.0f;
    for (int64_t col = t; col < cols; col += blockDim.x) {
        local_sum += expf(__half2float(x[row * cols + col]) - row_max);
    }
    sum_values[t] = local_sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) sum_values[t] += sum_values[t + step];
        __syncthreads();
    }
    float inverse_sum = 1.0f / sum_values[0];
    for (int64_t col = t; col < cols; col += blockDim.x) {
        float value = expf(__half2float(x[row * cols + col]) - row_max) * inverse_sum;
        y[row * cols + col] = __float2half_rn(value);
    }
}

__global__ void rmsnorm_kernel(
    const half* x, const half* gamma, half* y,
    int64_t rows, int64_t cols, float eps
) {
    extern __shared__ float partial[];
    int t = threadIdx.x;
    int64_t row = blockIdx.x;
    if (row >= rows) return;

    float local = 0.0f;
    for (int64_t col = t; col < cols; col += blockDim.x) {
        float value = __half2float(x[row * cols + col]);
        local += value * value;
    }
    partial[t] = local;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) partial[t] += partial[t + step];
        __syncthreads();
    }
    float scale = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
    for (int64_t col = t; col < cols; col += blockDim.x) {
        float value = __half2float(x[row * cols + col]);
        float weight = __half2float(gamma[col]);
        y[row * cols + col] = __float2half_rn(value * scale * weight);
    }
}

// 优化候选：warp shuffle 完成每个 warp 内的归约，只把每个 warp 的结果
// 写入很小的共享内存数组。它减少了树形共享内存归约的同步轮数，接口和
// 数值契约与 rmsnorm 保持一致，便于 benchmark/Agent 做一一对照。
__global__ void softmax_warp_kernel(
    const half* x, half* y, int64_t rows, int64_t cols
) {
    __shared__ float warp_values[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = (blockDim.x + 31) / 32;
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    float local_max = -INFINITY;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, __half2float(x[row * cols + col]));
    }
    local_max = warp_max(local_max);
    if (lane == 0) warp_values[warp] = local_max;
    __syncthreads();
    float row_max = (tid < warps) ? warp_values[tid] : -INFINITY;
    row_max = warp_max(row_max);
    if (tid == 0) warp_values[0] = row_max;
    __syncthreads();
    row_max = warp_values[0];
    // 先确保所有 warp 都把行最大值读入私有变量，再复用 warp_values 保存指数和。
    // 上一屏障保证“写完才能读”，这一屏障保证“读完才能覆盖”。
    __syncthreads();

    float local_sum = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        local_sum += expf(__half2float(x[row * cols + col]) - row_max);
    }
    local_sum = warp_sum(local_sum);
    if (lane == 0) warp_values[warp] = local_sum;
    __syncthreads();
    float total = (tid < warps) ? warp_values[tid] : 0.0f;
    total = warp_sum(total);
    if (tid == 0) warp_values[0] = total;
    __syncthreads();
    const float inverse_sum = 1.0f / warp_values[0];
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        float value = expf(__half2float(x[row * cols + col]) - row_max) * inverse_sum;
        y[row * cols + col] = __float2half_rn(value);
    }
}

__global__ void rmsnorm_warp_kernel(
    const half* x, const half* gamma, half* y,
    int64_t rows, int64_t cols, float eps
) {
    __shared__ float warp_values[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = (blockDim.x + 31) / 32;
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    float local = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        float value = __half2float(x[row * cols + col]);
        local += value * value;
    }
    local = warp_sum(local);
    if (lane == 0) warp_values[warp] = local;
    __syncthreads();
    float total = (tid < warps) ? warp_values[tid] : 0.0f;
    total = warp_sum(total);
    if (tid == 0) warp_values[0] = total;
    __syncthreads();
    const float scale = rsqrtf(warp_values[0] / static_cast<float>(cols) + eps);
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        float value = __half2float(x[row * cols + col]);
        float weight = __half2float(gamma[col]);
        y[row * cols + col] = __float2half_rn(value * scale * weight);
    }
}

__global__ void matmul_kernel(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n
) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = m * n;
    if (index >= total) return;
    int64_t row = index / n;
    int64_t col = index % n;
    float sum = 0.0f;
    for (int64_t inner = 0; inner < k; ++inner) {
        sum += __half2float(a[row * k + inner]) * __half2float(b[inner * n + col]);
    }
    y[index] = __float2half_rn(sum);
}

// 分块版本：每个 block 计算一个 TILE×TILE 的输出子块。
// A、B 的当前子块先放入共享内存，再由线程重复使用，减少对全局内存的访问。
template <int TILE>
__global__ void matmul_tiled_kernel(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n
) {
    extern __shared__ half tiled_shared[];
    half* a_tile = tiled_shared;
    half* b_tile = tiled_shared + TILE * TILE;

    const int tid = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TILE;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TILE;
    const int64_t tile_count = (k + TILE - 1) / TILE;
    float accumulator = 0.0f;

    for (int64_t tile = 0; tile < tile_count; ++tile) {
        const int64_t k0 = tile * TILE;

        // block 中的线程协作搬运两个输入 tile。越界元素补零，处理非整除 K。
        for (int index = tid; index < TILE * TILE; index += blockDim.x) {
            const int local_row = index / TILE;
            const int local_col = index % TILE;
            const int64_t a_row = row0 + local_row;
            const int64_t a_col = k0 + local_col;
            const int64_t b_row = k0 + local_row;
            const int64_t b_col = col0 + local_col;
            a_tile[index] = (a_row < m && a_col < k)
                ? a[a_row * k + a_col]
                : __float2half(0.0f);
            b_tile[index] = (b_row < k && b_col < n)
                ? b[b_row * n + b_col]
                : __float2half(0.0f);
        }
        __syncthreads();

        // 当前映射保证 blockDim.x >= TILE*TILE，每个有效线程负责一个输出元素。
        if (tid < TILE * TILE) {
            const int local_row = tid / TILE;
            const int local_col = tid % TILE;
            for (int inner = 0; inner < TILE; ++inner) {
                accumulator += __half2float(a_tile[local_row * TILE + inner]) *
                               __half2float(b_tile[inner * TILE + local_col]);
            }
        }
        __syncthreads();
    }

    if (tid < TILE * TILE) {
        const int64_t row = row0 + tid / TILE;
        const int64_t col = col0 + tid % TILE;
        if (row < m && col < n) y[row * n + col] = __float2half_rn(accumulator);
    }
}

void validate_block(int block) {
    TORCH_CHECK(block >= 32 && block <= 1024 && (block & (block - 1)) == 0,
                "block 必须是32..1024内的2的幂");
}

void validate_matrix(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 && x.is_contiguous(),
                "需要 CUDA、FP16、连续张量");
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0,
                "需要非空二维输入");
}

torch::Tensor softmax(torch::Tensor x, int block) {
    validate_matrix(x); validate_block(block);
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    softmax_kernel<<<x.size(0), block, 2 * block * sizeof(float), stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), x.size(0), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor gamma, int block) {
    validate_matrix(x); validate_block(block);
    TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kFloat16 &&
                gamma.is_contiguous() && gamma.dim() == 1 && gamma.size(0) == x.size(1),
                "gamma 必须是同设备、连续、FP16的一维向量，长度等于输入列数");
    TORCH_CHECK(gamma.device() == x.device(), "gamma 和 x 必须在同一设备");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    rmsnorm_kernel<<<x.size(0), block, block * sizeof(float), stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(gamma.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), x.size(0), x.size(1), 1e-5f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax_warp(torch::Tensor x, int block) {
    validate_matrix(x); validate_block(block);
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    softmax_warp_kernel<<<x.size(0), block, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), x.size(0), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor rmsnorm_warp(torch::Tensor x, torch::Tensor gamma, int block) {
    validate_matrix(x); validate_block(block);
    TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kFloat16 &&
                gamma.is_contiguous() && gamma.dim() == 1 && gamma.size(0) == x.size(1),
                "gamma 必须是同设备、连续、FP16的一维向量，长度等于输入列数");
    TORCH_CHECK(gamma.device() == x.device(), "gamma 和 x 必须在同一设备");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    rmsnorm_warp_kernel<<<x.size(0), block, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(gamma.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), x.size(0), x.size(1), 1e-5f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor matmul(torch::Tensor a, torch::Tensor b, int block) {
    validate_matrix(a); validate_matrix(b); validate_block(block);
    TORCH_CHECK(a.device() == b.device(), "两个矩阵必须在同一设备");
    TORCH_CHECK(a.size(1) == b.size(0), "矩阵内维度不匹配");
    c10::cuda::CUDAGuard guard(a.device());
    auto y = torch::empty({a.size(0), b.size(1)}, a.options());
    int64_t total = a.size(0) * b.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    matmul_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<const half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), a.size(0), a.size(1), b.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

int tile_width_for_block(int block) {
    // 让课程中允许的 block 都能运行，同时保证 TILE*TILE 不超过线程数。
    if (block <= 32) return 4;
    if (block <= 128) return 8;
    if (block <= 512) return 16;
    return 32;
}

template <int TILE>
void launch_matmul_tiled(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n, int block, cudaStream_t stream
) {
    dim3 grid(
        static_cast<unsigned int>((n + TILE - 1) / TILE),
        static_cast<unsigned int>((m + TILE - 1) / TILE));
    const size_t shared_bytes = 2 * TILE * TILE * sizeof(half);
    matmul_tiled_kernel<TILE><<<grid, block, shared_bytes, stream>>>(a, b, y, m, k, n);
}

// 与 matmul 保持相同的 Python 接口，便于 benchmark 和 Agent 只替换 task。
// block 选择线程数，同时决定共享内存 tile 的宽度。
// 联合调参版本中 TILE 和 BLOCK 相互独立，每个线程可负责多个输出。
template <int TILE, int BLOCK>
__global__ void matmul_tuned_kernel(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n
) {
    __shared__ float a_tile[TILE * TILE];
    __shared__ float b_tile[TILE * TILE];
    constexpr int outputs_per_thread = TILE * TILE / BLOCK;
    const int tid = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TILE;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TILE;
    float sums[outputs_per_thread] = {};

    for (int64_t k0 = 0; k0 < k; k0 += TILE) {
        for (int index = tid; index < TILE * TILE; index += BLOCK) {
            const int row = index / TILE;
            const int col = index % TILE;
            a_tile[index] = row0 + row < m && k0 + col < k
                ? __half2float(a[(row0 + row) * k + k0 + col]) : 0.0f;
            b_tile[index] = k0 + row < k && col0 + col < n
                ? __half2float(b[(k0 + row) * n + col0 + col]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int inner = 0; inner < TILE; ++inner) {
            #pragma unroll
            for (int slot = 0; slot < outputs_per_thread; ++slot) {
                const int index = tid + slot * BLOCK;
                sums[slot] += a_tile[(index / TILE) * TILE + inner] *
                              b_tile[inner * TILE + index % TILE];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int slot = 0; slot < outputs_per_thread; ++slot) {
        const int index = tid + slot * BLOCK;
        const int64_t row = row0 + index / TILE;
        const int64_t col = col0 + index % TILE;
        if (row < m && col < n) y[row * n + col] = __float2half_rn(sums[slot]);
    }
}

template <int TILE, int BLOCK>
void launch_matmul_tuned(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n, cudaStream_t stream
) {
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
    matmul_tuned_kernel<TILE, BLOCK><<<grid, BLOCK, 0, stream>>>(a, b, y, m, k, n);
}

template <int TILE>
void dispatch_matmul_tuned(
    const half* a, const half* b, half* y,
    int64_t m, int64_t k, int64_t n, int block, cudaStream_t stream
) {
    switch (block) {
        case 64:
            launch_matmul_tuned<TILE, 64>(a, b, y, m, k, n, stream);
            break;
        case 128:
            if constexpr (TILE >= 16) launch_matmul_tuned<TILE, 128>(a, b, y, m, k, n, stream);
            break;
        case 256:
            if constexpr (TILE >= 16) launch_matmul_tuned<TILE, 256>(a, b, y, m, k, n, stream);
            break;
        case 512:
            if constexpr (TILE >= 32) launch_matmul_tuned<TILE, 512>(a, b, y, m, k, n, stream);
            break;
    }
}

torch::Tensor matmul_tiled(torch::Tensor a, torch::Tensor b, int block, int tile = 0) {
    validate_matrix(a); validate_matrix(b); validate_block(block);
    TORCH_CHECK(a.device() == b.device(), "两个矩阵必须在同一设备");
    TORCH_CHECK(a.size(1) == b.size(0), "矩阵内维度不匹配");
    TORCH_CHECK(tile == 0 || ((tile == 8 || tile == 16 || tile == 32) &&
                block >= 64 && block <= 512 && block <= tile * tile),
                "显式 tile 只支持 8/16/32，block 为 64/128/256/512 且不超过 tile*tile");
    const int width = tile == 0 ? tile_width_for_block(block) : tile;
    TORCH_CHECK((a.size(0) + width - 1) / width <= 65535,
                "输出行数超过二维 grid.y 支持范围");
    c10::cuda::CUDAGuard guard(a.device());
    auto y = torch::empty({a.size(0), b.size(1)}, a.options());
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    const half* a_ptr = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
    const half* b_ptr = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
    half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
    // tile=0 沿用原来的固定分块路径，保留三参数调用和历史对照。
    if (tile != 0) {
        switch (tile) {
            case 8:
                dispatch_matmul_tuned<8>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
                break;
            case 16:
                dispatch_matmul_tuned<16>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
                break;
            case 32:
                dispatch_matmul_tuned<32>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
                break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y;
    }
    switch (tile_width_for_block(block)) {
        case 4:
            launch_matmul_tiled<4>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
            break;
        case 8:
            launch_matmul_tiled<8>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
            break;
        case 16:
            launch_matmul_tiled<16>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
            break;
        default:
            launch_matmul_tiled<32>(a_ptr, b_ptr, y_ptr, a.size(0), a.size(1), b.size(1), block, stream);
            break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax", &softmax);
    m.def("rmsnorm", &rmsnorm);
    m.def("softmax_warp", &softmax_warp);
    m.def("rmsnorm_warp", &rmsnorm_warp);
    m.def("matmul", &matmul);
    m.def("matmul_tiled", &matmul_tiled, pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("block"), pybind11::arg("tile") = 0);
}
