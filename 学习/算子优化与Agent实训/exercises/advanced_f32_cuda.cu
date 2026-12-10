// weekly-v2.0: Softmax/RMSNorm/LayerNorm(F32-v1), and two F16-RND baselines.
// The old exercises/advanced_cuda.cu remains the historical FP16 learning version.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cmath>
#include <tuple>
#include <pybind11/stl.h>

constexpr float kEps = 1e-5f;

__device__ __forceinline__ void reduce_sum(float* values, int tid, int block) {
    for (int step = block / 2; step > 0; step >>= 1) {
        if (tid < step) values[tid] += values[tid + step];
        __syncthreads();
    }
}

__global__ void layer_norm_kernel(
    const float* x, const float* gamma, const float* beta, float* y,
    int64_t rows, int64_t cols, float eps
) {
    extern __shared__ float shared[];
    float* sums = shared;
    float* values = shared + blockDim.x;
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        sum += x[row * cols + col];
    }
    sums[tid] = sum;
    __syncthreads();
    reduce_sum(sums, tid, blockDim.x);
    const float mean = sums[0] / static_cast<float>(cols);

    float variance = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        const float delta = x[row * cols + col] - mean;
        variance += delta * delta;
    }
    values[tid] = variance;
    __syncthreads();
    reduce_sum(values, tid, blockDim.x);
    const float inv_std = rsqrtf(values[0] / static_cast<float>(cols) + eps);

    for (int64_t col = tid; col < cols; col += blockDim.x) {
        const float normalized = (x[row * cols + col] - mean) * inv_std;
        y[row * cols + col] = normalized * gamma[col] + beta[col];
    }
}

__global__ void matmul_to_half_kernel(
    const half* a, const half* b, half* c,
    int64_t m, int64_t k, int64_t n
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= m * n) return;
    const int64_t row = index / n;
    const int64_t col = index % n;
    float sum = 0.0f;
    for (int64_t inner = 0; inner < k; ++inner) {
        sum += __half2float(a[row * k + inner]) * __half2float(b[inner * n + col]);
    }
    c[index] = __float2half_rn(sum);
}

__global__ void add_bias_to_half_kernel(
    const half* c, const half* bias, half* d, int64_t total, int64_t n
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int64_t col = index % n;
    d[index] = __float2half_rn(__half2float(c[index]) + __half2float(bias[col]));
}

__global__ void silu_half_kernel(const half* d, half* y, int64_t total) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const float value = __half2float(d[index]);
    const float sigmoid = 1.0f / (1.0f + expf(-value));
    y[index] = __float2half_rn(value * sigmoid);
}

__global__ void residual_add_half_kernel(
    const half* x, const half* residual, half* u, int64_t total
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    u[index] = __float2half_rn(__half2float(x[index]) + __half2float(residual[index]));
}

__global__ void rms_norm_half_kernel(
    const half* u, const half* gamma, half* y,
    int64_t rows, int64_t cols, float eps
) {
    extern __shared__ float partial[];
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    float sum_sq = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        const float value = __half2float(u[row * cols + col]);
        sum_sq += value * value;
    }
    partial[tid] = sum_sq;
    __syncthreads();
    reduce_sum(partial, tid, blockDim.x);
    const float scale = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        const float value = __half2float(u[row * cols + col]);
        y[row * cols + col] = __float2half_rn(value * scale * __half2float(gamma[col]));
    }
}

void validate_block(int block) {
    TORCH_CHECK(block >= 32 && block <= 1024 && (block & (block - 1)) == 0,
                "block 必须是32到1024之间的2次幂");
}

void validate_matrix(torch::Tensor tensor, at::ScalarType dtype, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " 必须在 CUDA 上");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " dtype 不符合任务契约");
    TORCH_CHECK(tensor.dim() == 2 && tensor.is_contiguous(), name, " 必须是连续二维 Tensor");
    TORCH_CHECK(tensor.size(0) > 0 && tensor.size(1) > 0, name, " 维度必须为正");
}

void validate_vector(torch::Tensor tensor, at::ScalarType dtype, int64_t length, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " 必须在 CUDA 上");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " dtype 不符合任务契约");
    TORCH_CHECK(tensor.dim() == 1 && tensor.is_contiguous() && tensor.size(0) == length,
                name, " 必须是连续且长度匹配的一维 Tensor");
}

// Baseline: one block per row, separate shared buffers for max and sum.
// FP32 throughout; no half conversion and no fast-math compiler option.
__global__ void softmax_f32_kernel(const float* x, float* y, int64_t cols) {
    extern __shared__ float scratch[];
    float* maxima = scratch;
    float* sums = scratch + blockDim.x;
    const int tid = threadIdx.x;
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * cols;
    float maximum = -INFINITY;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        maximum = fmaxf(maximum, x[row_offset + col]);
    }
    maxima[tid] = maximum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) maxima[tid] = fmaxf(maxima[tid], maxima[tid + step]);
        __syncthreads();
    }
    const float row_max = maxima[0];
    float sum = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        sum += expf(x[row_offset + col] - row_max);
    }
    sums[tid] = sum;
    __syncthreads();
    reduce_sum(sums, tid, blockDim.x);
    const float inverse_sum = 1.0f / sums[0];
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        y[row_offset + col] = expf(x[row_offset + col] - row_max) * inverse_sum;
    }
}

torch::Tensor softmax_f32(torch::Tensor x, int block) {
    validate_matrix(x, at::kFloat, "x");
    validate_block(block);
    TORCH_CHECK(x.size(0) <= 2147483647LL, "行数超过 grid.x 上限");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    softmax_f32_kernel<<<x.size(0), block, 2 * block * sizeof(float), stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// Baseline: one block computes the FP32 sum of squares for one row.
__global__ void rmsnorm_f32_kernel(
    const float* x, const float* gamma, float* y, int64_t cols
) {
    extern __shared__ float partial[];
    const int tid = threadIdx.x;
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * cols;
    float sum_sq = 0.0f;
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        const float value = x[offset + col];
        sum_sq += value * value;
    }
    partial[tid] = sum_sq;
    __syncthreads();
    reduce_sum(partial, tid, blockDim.x);
    const float scale = rsqrtf(partial[0] / static_cast<float>(cols) + kEps);
    for (int64_t col = tid; col < cols; col += blockDim.x) {
        y[offset + col] = x[offset + col] * scale * gamma[col];
    }
}

torch::Tensor rmsnorm_f32(torch::Tensor x, torch::Tensor gamma, int block) {
    validate_matrix(x, at::kFloat, "x");
    validate_vector(gamma, at::kFloat, x.size(1), "gamma");
    TORCH_CHECK(x.device() == gamma.device(), "输入必须在同一设备");
    validate_block(block);
    TORCH_CHECK(x.size(0) <= 2147483647LL, "行数超过 grid.x 上限");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    rmsnorm_f32_kernel<<<x.size(0), block, block * sizeof(float), stream>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), y.data_ptr<float>(), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor layer_norm(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int block) {
    validate_matrix(x, at::kFloat, "x");
    validate_vector(gamma, at::kFloat, x.size(1), "gamma");
    validate_vector(beta, at::kFloat, x.size(1), "beta");
    TORCH_CHECK(x.device() == gamma.device() && x.device() == beta.device(), "输入必须在同一设备");
    validate_block(block);
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    layer_norm_kernel<<<x.size(0), block, 2 * block * sizeof(float), stream>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), y.data_ptr<float>(),
        x.size(0), x.size(1), kEps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> matmul_bias_silu_stages(
    torch::Tensor a, torch::Tensor b, torch::Tensor bias, int block) {
    validate_matrix(a, at::kHalf, "a");
    validate_matrix(b, at::kHalf, "b");
    validate_vector(bias, at::kHalf, b.size(1), "bias");
    TORCH_CHECK(a.device() == b.device() && a.device() == bias.device(), "输入必须在同一设备");
    TORCH_CHECK(a.size(1) == b.size(0), "矩阵内维度不匹配");
    validate_block(block);
    c10::cuda::CUDAGuard guard(a.device());
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    auto d = torch::empty_like(c);
    auto y = torch::empty_like(c);
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    const int64_t total = a.size(0) * b.size(1);
    const int grid = static_cast<int>((total + block - 1) / block);
    matmul_to_half_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<half*>(c.data_ptr<at::Half>()), a.size(0), a.size(1), b.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    add_bias_to_half_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(bias.data_ptr<at::Half>()),
        reinterpret_cast<half*>(d.data_ptr<at::Half>()), total, b.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    silu_half_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(d.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(c, d, y);
}

torch::Tensor matmul_bias_silu(torch::Tensor a, torch::Tensor b, torch::Tensor bias, int block) {
    return std::get<2>(matmul_bias_silu_stages(a, b, bias, block));
}

// Standalone stage calls are diagnostics. Their wrapper costs are not additive
// pieces of the full-call latency; full-call ranking always uses the entry above.
torch::Tensor mbs_matmul(torch::Tensor a, torch::Tensor b, int block) {
    validate_matrix(a, at::kHalf, "a");
    validate_matrix(b, at::kHalf, "b");
    TORCH_CHECK(a.device() == b.device() && a.size(1) == b.size(0), "invalid MatMul inputs");
    validate_block(block);
    c10::cuda::CUDAGuard guard(a.device());
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    const int64_t total = c.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    matmul_to_half_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<const half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<half*>(c.data_ptr<at::Half>()), a.size(0), a.size(1), b.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor mbs_bias(torch::Tensor c, torch::Tensor bias, int block) {
    validate_matrix(c, at::kHalf, "c");
    validate_vector(bias, at::kHalf, c.size(1), "bias");
    TORCH_CHECK(c.device() == bias.device(), "inputs must use the same device");
    validate_block(block);
    c10::cuda::CUDAGuard guard(c.device());
    auto d = torch::empty_like(c);
    const int64_t total = c.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(c.get_device()).stream();
    add_bias_to_half_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<const half*>(c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(bias.data_ptr<at::Half>()),
        reinterpret_cast<half*>(d.data_ptr<at::Half>()), total, c.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d;
}

torch::Tensor mbs_silu(torch::Tensor d, int block) {
    validate_matrix(d, at::kHalf, "d");
    validate_block(block);
    c10::cuda::CUDAGuard guard(d.device());
    auto y = torch::empty_like(d);
    const int64_t total = d.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(d.get_device()).stream();
    silu_half_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<const half*>(d.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::tuple<torch::Tensor, torch::Tensor> residual_rms_norm_stages(
    torch::Tensor x, torch::Tensor residual, torch::Tensor gamma, int block) {
    validate_matrix(x, at::kHalf, "x");
    validate_matrix(residual, at::kHalf, "residual");
    validate_vector(gamma, at::kHalf, x.size(1), "gamma");
    TORCH_CHECK(x.sizes() == residual.sizes(), "x 和 residual 形状必须相同");
    TORCH_CHECK(x.device() == residual.device() && x.device() == gamma.device(), "输入必须在同一设备");
    validate_block(block);
    c10::cuda::CUDAGuard guard(x.device());
    auto u = torch::empty_like(x);
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int64_t total = x.numel();
    const int grid = static_cast<int>((total + block - 1) / block);
    residual_add_half_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
        reinterpret_cast<half*>(u.data_ptr<at::Half>()), total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    rms_norm_half_kernel<<<x.size(0), block, block * sizeof(float), stream>>>(
        reinterpret_cast<const half*>(u.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(gamma.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), x.size(0), x.size(1), kEps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(u, y);
}

torch::Tensor residual_rms_norm(torch::Tensor x, torch::Tensor residual, torch::Tensor gamma, int block) {
    return std::get<1>(residual_rms_norm_stages(x, residual, gamma, block));
}

torch::Tensor rrn_add(torch::Tensor x, torch::Tensor residual, int block) {
    validate_matrix(x, at::kHalf, "x");
    validate_matrix(residual, at::kHalf, "residual");
    TORCH_CHECK(x.sizes() == residual.sizes() && x.device() == residual.device(), "invalid residual inputs");
    validate_block(block);
    c10::cuda::CUDAGuard guard(x.device());
    auto u = torch::empty_like(x);
    const int64_t total = x.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    residual_add_half_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
        reinterpret_cast<half*>(u.data_ptr<at::Half>()), total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return u;
}

torch::Tensor rrn_norm(torch::Tensor u, torch::Tensor gamma, int block) {
    validate_matrix(u, at::kHalf, "u");
    validate_vector(gamma, at::kHalf, u.size(1), "gamma");
    TORCH_CHECK(u.device() == gamma.device(), "inputs must use the same device");
    validate_block(block);
    c10::cuda::CUDAGuard guard(u.device());
    auto y = torch::empty_like(u);
    auto stream = c10::cuda::getCurrentCUDAStream(u.get_device()).stream();
    rms_norm_half_kernel<<<u.size(0), block, block * sizeof(float), stream>>>(
        reinterpret_cast<const half*>(u.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(gamma.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), u.size(0), u.size(1), kEps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// OP06/F32-v1: scalar FP32 FMA, with no reduced precision operands.
__global__ void matmul_f32_kernel(const float* a, const float* b, float* c,
                                  int64_t m, int64_t k, int64_t n) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= m * n) return;
    const int64_t row = index / n, col = index % n;
    float sum = 0.f;
    for (int64_t p = 0; p < k; ++p) sum = fmaf(a[row * k + p], b[p * n + col], sum);
    c[index] = sum;
}

__global__ void matmul_f32_tiled_kernel(const float* a, const float* b, float* c,
                                        int64_t m, int64_t k, int64_t n) {
    constexpr int tile = 16;
    __shared__ float sa[tile][tile], sb[tile][tile];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * tile + ty;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * tile + tx;
    float sum = 0.f;
    for (int64_t base = 0; base < k; base += tile) {
        sa[ty][tx] = row < m && base + tx < k ? a[row * k + base + tx] : 0.f;
        sb[ty][tx] = base + ty < k && col < n ? b[(base + ty) * n + col] : 0.f;
        __syncthreads();  // All threads, including masked output lanes, participate.
        #pragma unroll
        for (int p = 0; p < tile; ++p) sum = fmaf(sa[ty][p], sb[p][tx], sum);
        __syncthreads();  // Finish reading this tile before replacing it.
    }
    if (row < m && col < n) c[row * n + col] = sum;
}

// H1: BM/BN and the 16x16 thread block stay fixed. BK alone determines the
// shared-memory extent, cooperative load iterations and K-loop length.
template<int BK>
__global__ void matmul_f32_bk_kernel(const float* a, const float* b, float* c,
                                    int64_t m, int64_t k, int64_t n) {
    constexpr int BM = 16, BN = 16;
    __shared__ float sa[BM][BK], sb[BK][BN];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * BN + tx;
    const int64_t row_base = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t col_base = static_cast<int64_t>(blockIdx.x) * BN;
    float sum = 0.f;
    for (int64_t base = 0; base < k; base += BK) {
        for (int index = tid; index < BM * BK; index += BM * BN) {
            const int ar = index / BK, ak = index % BK;
            const int bk = index / BN, bc = index % BN;
            sa[ar][ak] = row_base + ar < m && base + ak < k ? a[(row_base + ar) * k + base + ak] : 0.f;
            sb[bk][bc] = base + bk < k && col_base + bc < n ? b[(base + bk) * n + col_base + bc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < BK; ++p) sum = fmaf(sa[ty][p], sb[p][tx], sum);
        __syncthreads();
    }
    if (row_base + ty < m && col_base + tx < n) c[(row_base + ty) * n + col_base + tx] = sum;
}

// H2: preserve the original per-thread row/column coordinates. The inner
// load loop only advances K in chunks of 16; BK16 reduces to the original load.
template<int BK>
__global__ void matmul_f32_bk_row_kernel(const float* a, const float* b, float* c,
                                        int64_t m, int64_t k, int64_t n) {
    constexpr int BM = 16, BN = 16;
    __shared__ float sa[BM][BK], sb[BK][BN];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * BM + ty;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * BN + tx;
    float sum = 0.f;
    for (int64_t base = 0; base < k; base += BK) {
        #pragma unroll
        for (int offset = 0; offset < BK; offset += 16) {
            sa[ty][offset + tx] = row < m && base + offset + tx < k ? a[row * k + base + offset + tx] : 0.f;
            sb[offset + ty][tx] = base + offset + ty < k && col < n ? b[(base + offset + ty) * n + col] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < BK; ++p) sum = fmaf(sa[ty][p], sb[p][tx], sum);
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = sum;
}

torch::Tensor matmul_f32_impl(torch::Tensor a, torch::Tensor b, int block, bool tiled, int bk = 0, bool row_load = false) {
    validate_matrix(a, at::kFloat, "a");
    validate_matrix(b, at::kFloat, "b");
    TORCH_CHECK(a.device() == b.device(), "inputs must use the same device");
    TORCH_CHECK(a.size(1) == b.size(0), "matrix inner dimensions must match");
    validate_block(block);
    TORCH_CHECK(!tiled || block == 256, "tile16 uses exactly 16x16=256 threads");
    TORCH_CHECK(bk == 0 || (tiled && (bk == 16 || bk == 32)), "H1 supports BK16/BK32 with a fixed 16x16 block");
    TORCH_CHECK(!row_load || bk == 16 || bk == 32, "row load requires an explicit BK16/BK32");
    const int64_t m = a.size(0), k = a.size(1), n = b.size(1);
    TORCH_CHECK(m <= 2147483647LL / n, "output too large for this teaching kernel");
    c10::cuda::CUDAGuard guard(a.device());
    auto c = torch::empty({m, n}, a.options());
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    if (tiled) {
        TORCH_CHECK((m + 15) / 16 <= 65535, "tile grid.y exceeds limit");
        const dim3 grid((n + 15) / 16, (m + 15) / 16), threads(16, 16);
        if (row_load && bk == 16) {
            matmul_f32_bk_row_kernel<16><<<grid, threads, 0, stream>>>(
                a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
        } else if (row_load && bk == 32) {
            matmul_f32_bk_row_kernel<32><<<grid, threads, 0, stream>>>(
                a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
        } else if (bk == 16) {
            matmul_f32_bk_kernel<16><<<grid, threads, 0, stream>>>(
                a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
        } else if (bk == 32) {
            matmul_f32_bk_kernel<32><<<grid, threads, 0, stream>>>(
                a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
        } else {
            matmul_f32_tiled_kernel<<<grid, threads, 0, stream>>>(
                a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
        }
    } else {
        matmul_f32_kernel<<<(m * n + block - 1) / block, block, 0, stream>>>(
            a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, k, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor matmul_f32(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, false);
}

torch::Tensor matmul_f32_tiled(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, true);
}

torch::Tensor matmul_f32_bk16(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, true, 16);
}

torch::Tensor matmul_f32_bk32(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, true, 32);
}

torch::Tensor matmul_f32_row_bk16(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, true, 16, true);
}

torch::Tensor matmul_f32_row_bk32(torch::Tensor a, torch::Tensor b, int block) {
    return matmul_f32_impl(a, b, block, true, 32, true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul_f32", &matmul_f32);
    m.def("matmul_f32_tiled", &matmul_f32_tiled);
    m.def("matmul_f32_bk16", &matmul_f32_bk16);
    m.def("matmul_f32_bk32", &matmul_f32_bk32);
    m.def("matmul_f32_row_bk16", &matmul_f32_row_bk16);
    m.def("matmul_f32_row_bk32", &matmul_f32_row_bk32);
    m.def("rmsnorm_f32", &rmsnorm_f32);
    m.def("softmax_f32", &softmax_f32);
    m.def("layer_norm", &layer_norm);
    m.def("matmul_bias_silu", &matmul_bias_silu);
    m.def("matmul_bias_silu_stages", &matmul_bias_silu_stages);
    m.def("mbs_matmul", &mbs_matmul);
    m.def("mbs_bias", &mbs_bias);
    m.def("mbs_silu", &mbs_silu);
    m.def("residual_rms_norm", &residual_rms_norm);
    m.def("residual_rms_norm_stages", &residual_rms_norm_stages);
    m.def("rrn_add", &rrn_add);
    m.def("rrn_norm", &rrn_norm);
}
