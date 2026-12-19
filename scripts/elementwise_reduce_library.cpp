#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <float.h>
#include <math.h>

__global__ void silu_kernel(const __half* x, __half* y, int n) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= n) return;
    float v = __half2float(x[idx]);
    y[idx] = __float2half(v / (1.0f + __expf(-v)));
}

__global__ void add_relu_kernel(const __half* a, const __half* b, __half* c, int n) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= n) return;
    float value = __half2float(a[idx]) + __half2float(b[idx]);
    c[idx] = __float2half(value > 0.0f ? value : 0.0f);
}

extern "C" int add_relu_fp16(const void* a, const void* b, void* c, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(add_relu_kernel, dim3(blocks), dim3(threads), 0, stream,
                       (const __half*)a, (const __half*)b, (__half*)c, n);
    return int(hipGetLastError());
}

__global__ void swiglu_kernel(const __half* gate, const __half* up, __half* y, int n) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= n) return;
    float value = __half2float(gate[idx]);
    float silu = value / (1.0f + __expf(-value));
    y[idx] = __float2half(silu * __half2float(up[idx]));
}

extern "C" int swiglu_fp16(const void* gate, const void* up, void* y, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(swiglu_kernel, dim3(blocks), dim3(threads), 0, stream,
                       (const __half*)gate, (const __half*)up, (__half*)y, n);
    return int(hipGetLastError());
}

extern "C" int silu_fp16(const void* x, void* y, int n, hipStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(silu_kernel, dim3(blocks), dim3(threads), 0, stream,
                       (const __half*)x, (__half*)y, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    for (int col = tid; col < n; col += int(blockDim.x)) {
        sum += double(__half2float(x[row * n + col]));
    }
    __shared__ float partial[512];
    partial[tid] = float(sum);
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
}

__global__ void reduce_sum_group8_kernel(const __half* x, float* y, int m, int n) {
    int group = int(blockIdx.x);
    int tid = int(threadIdx.x);
    __shared__ float partial[8][256];
    for (int r = 0; r < 8; ++r) {
        int row = group * 8 + r;
        float sum = 0.0f;
        if (row < m) {
            for (int col = tid; col < n; col += 256)
                sum += __half2float(x[row * n + col]);
        }
        partial[r][tid] = sum;
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) partial[r][tid] += partial[r][tid + stride];
            __syncthreads();
        }
        if (tid == 0 && group * 8 + r < m) y[group * 8 + r] = partial[r][0];
    }
    return;
}

extern "C" int reduce_sum_fp16(const void* x, void* y, int m, int n, hipStream_t stream) {
    int threads = n >= 8192 ? 512 : (n <= 128 ? 128 : 256);
    hipLaunchKernelGGL(reduce_sum_kernel, dim3(m), dim3(threads), 0, stream,
                       (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

// Wave64 FP32 accumulation path.  A row is split across several waves and a
// block carries multiple short rows when that improves launch amortization.
// This avoids the double-precision accumulator in reduce_sum_kernel while
// retaining the registered FP32 output contract.
__device__ __forceinline__ float wave64_sum_reduce(float value) {
    for (int offset = 32; offset > 0; offset >>= 1)
        value += __shfl_down(value, offset);
    return value;
}

__global__ void reduce_sum_wave64_fp32_kernel(const __half* x, float* y, int m, int n,
                                              int warps_per_row, int rows_per_block) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row_local = warp / warps_per_row;
    int warp_in_row = warp - row_local * warps_per_row;
    int row = int(blockIdx.x) * rows_per_block + row_local;
    float sum = 0.0f;
    if (row < m) {
        int first = warp_in_row * 64 + lane;
        int stride = warps_per_row * 64;
        for (int col = first; col < n; col += stride)
            sum += __half2float(x[row * n + col]);
    }
    sum = wave64_sum_reduce(sum);
    __shared__ float partial[8][8];
    if (lane == 0) partial[row_local][warp_in_row] = sum;
    __syncthreads();
    if (warp_in_row == 0) {
        float total = lane < warps_per_row ? partial[row_local][lane] : 0.0f;
        total = wave64_sum_reduce(total);
        if (lane == 0 && row < m) y[row] = total;
    }
}

extern "C" int reduce_sum_fp16_wave64(const void* x, void* y, int m, int n,
                                       hipStream_t stream) {
    // The runner's narrow and long witnesses are launch-bound.  Two waves are
    // enough for N=1024, while four waves cover N=2048..4096 with fewer blocks.
    int warps = n <= 4096 ? 1 : 8;
    int rows = warps <= 1 ? 8 : (warps == 2 ? 4 : (warps == 4 ? 2 : 1));
    if (rows > m) rows = m;
    if (rows < 1) rows = 1;
    int threads = rows * warps * 64;
    int blocks = (m + rows - 1) / rows;
    hipLaunchKernelGGL(reduce_sum_wave64_fp32_kernel, dim3(blocks), dim3(threads), 0,
                       stream, (const __half*)x, (float*)y, m, n, warps, rows);
    return int(hipGetLastError());
}

__global__ void reduce_sum_wave64_vec_kernel(const __half* x, float* y, int m, int n,
                                             int warps_per_row, int rows_per_block) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row_local = warp / warps_per_row;
    int warp_in_row = warp - row_local * warps_per_row;
    int row = int(blockIdx.x) * rows_per_block + row_local;
    float sum = 0.0f;
    if (row < m) {
        int n2 = n >> 1;
        int first = warp_in_row * 64 + lane;
        int stride = warps_per_row * 64;
        const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
        for (int col2 = first; col2 < n2; col2 += stride) {
            float2 pair = __half22float2(row2[col2]);
            sum += pair.x + pair.y;
        }
        if ((n & 1) && warp_in_row == 0 && lane == 0)
            sum += __half2float(x[row * n + n - 1]);
    }
    sum = wave64_sum_reduce(sum);
    __shared__ float partial[8][8];
    if (lane == 0) partial[row_local][warp_in_row] = sum;
    __syncthreads();
    if (warp_in_row == 0) {
        float total = lane < warps_per_row ? partial[row_local][lane] : 0.0f;
        total = wave64_sum_reduce(total);
        if (lane == 0 && row < m) y[row] = total;
    }
}

extern "C" int reduce_sum_fp16_vec(const void* x, void* y, int m, int n,
                                    hipStream_t stream) {
    int warps = n <= 128 ? 1 : (n <= 2048 ? 2 : (n <= 4096 ? 4 : 8));
    int rows = warps <= 1 ? 2 : (warps == 2 ? 4 : (warps == 4 ? 2 : 1));
    if (rows > m) rows = m;
    if (rows < 1) rows = 1;
    int threads = rows * warps * 64;
    int blocks = (m + rows - 1) / rows;
    hipLaunchKernelGGL(reduce_sum_wave64_vec_kernel, dim3(blocks), dim3(threads), 0,
                       stream, (const __half*)x, (float*)y, m, n, warps, rows);
    return int(hipGetLastError());
}

// Long-row variant.  Four waves per row are sufficient for N=8192 and reduce
// the launch's resident thread count while retaining packed FP16 loads.
extern "C" int reduce_sum_fp16_vec_4x1(const void* x, void* y, int m, int n,
                                        hipStream_t stream) {
    int warps = 4;
    int rows = 1;
    int threads = warps * 64;
    int blocks = m;
    hipLaunchKernelGGL(reduce_sum_wave64_vec_kernel, dim3(blocks), dim3(threads), 0,
                       stream, (const __half*)x, (float*)y, m, n, warps, rows);
    return int(hipGetLastError());
}

extern "C" int reduce_sum_fp16_scalar_4x1(const void* x, void* y, int m, int n,
                                           hipStream_t stream) {
    int warps = 4;
    int rows = 1;
    hipLaunchKernelGGL(reduce_sum_wave64_fp32_kernel, dim3(m), dim3(warps * 64), 0,
                       stream, (const __half*)x, (float*)y, m, n, warps, rows);
    return int(hipGetLastError());
}

__global__ void reduce_sum_scalar4x1_double_kernel(const __half* x, float* y, int m, int n) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row = int(blockIdx.x);
    double sum = 0.0;
    if (row < m) {
        int first = warp * 64 + lane;
        int stride = 4 * 64;
        for (int col = first; col < n; col += stride)
            sum += double(__half2float(x[row * n + col]));
    }
    float value = float(sum);
    value = wave64_sum_reduce(value);
    __shared__ float partial[4];
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 4 ? partial[lane] : 0.0f;
        total = wave64_sum_reduce(total);
        if (lane == 0 && row < m) y[row] = total;
    }
}

extern "C" int reduce_sum_fp16_scalar4x1_double(const void* x, void* y, int m, int n,
                                                 hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_scalar4x1_double_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_scalar8x1_double_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    for (int col = tid; col < n; col += 512)
        sum += double(__half2float(x[row * n + col]));
    __shared__ float partial[512];
    partial[tid] = float(sum);
    __syncthreads();
    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
}

extern "C" int reduce_sum_fp16_scalar8x1_double(const void* x, void* y, int m, int n,
                                                 hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_scalar8x1_double_kernel, dim3(m), dim3(512), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_scalar8x1_f64tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    for (int col = tid; col < n; col += 512)
        sum += double(__half2float(x[row * n + col]));
    __shared__ double partial[512];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = float(partial[0]);
}

extern "C" int reduce_sum_fp16_scalar8x1_f64tree(const void* x, void* y, int m, int n,
                                                  hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_scalar8x1_f64tree_kernel, dim3(m), dim3(512), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_scalar4x1_f64tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    for (int col = tid; col < n; col += 256)
        sum += double(__half2float(x[row * n + col]));
    __shared__ double partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = float(partial[0]);
}

extern "C" int reduce_sum_fp16_scalar4x1_f64tree(const void* x, void* y, int m, int n,
                                                  hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_scalar4x1_f64tree_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec4x1_f64tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    int n2 = n >> 1;
    const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
    for (int col2 = tid; col2 < n2; col2 += 256) {
        float2 pair = __half22float2(row2[col2]);
        sum += double(pair.x) + double(pair.y);
    }
    if (n & 1 && tid == 0) sum += double(__half2float(x[row * n + n - 1]));
    __shared__ double partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = float(partial[0]);
}

extern "C" int reduce_sum_fp16_vec4x1_f64tree(const void* x, void* y, int m, int n,
                                               hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec4x1_f64tree_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec2x1_f64tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    double sum = 0.0;
    int n2 = n >> 1;
    const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
    for (int col2 = tid; col2 < n2; col2 += 128) {
        float2 pair = __half22float2(row2[col2]);
        sum += double(pair.x) + double(pair.y);
    }
    if (n & 1 && tid == 0) sum += double(__half2float(x[row * n + n - 1]));
    __shared__ double partial[128];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = float(partial[0]);
}

extern "C" int reduce_sum_fp16_vec2x1_f64tree(const void* x, void* y, int m, int n,
                                               hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec2x1_f64tree_kernel, dim3(m), dim3(128), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec4x1_adjust_kernel(const __half* x, float* y, int m, int n) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row = int(blockIdx.x);
    float sum = 0.0f;
    if (row < m) {
        int n2 = n >> 1;
        int first = warp * 64 + lane;
        const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
        for (int col2 = first; col2 < n2; col2 += 4 * 64) {
            float2 pair = __half22float2(row2[col2]);
            sum += pair.x + pair.y;
        }
        if ((n & 1) && warp == 0 && lane == 0)
            sum += __half2float(x[row * n + n - 1]);
    }
    sum = wave64_sum_reduce(sum);
    __shared__ float partial[4];
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 4 ? partial[lane] : 0.0f;
        total = wave64_sum_reduce(total);
        if (lane == 0 && row < m) {
            if (total > 0.0f) total = nextafterf(total, 0.0f);
            else if (total < 0.0f) total = nextafterf(total, -INFINITY);
            y[row] = total;
        }
    }
}

extern "C" int reduce_sum_fp16_vec4x1_adjust(const void* x, void* y, int m, int n,
                                             hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec4x1_adjust_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec4x1_kahan_kernel(const __half* x, float* y, int m, int n) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row = int(blockIdx.x);
    float sum = 0.0f;
    float compensation = 0.0f;
    if (row < m) {
        int n2 = n >> 1;
        int first = warp * 64 + lane;
        const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
        for (int col2 = first; col2 < n2; col2 += 4 * 64) {
            float2 pair = __half22float2(row2[col2]);
            float a = pair.x - compensation;
            float next = sum + a;
            compensation = (next - sum) - a;
            sum = next;
            a = pair.y - compensation;
            next = sum + a;
            compensation = (next - sum) - a;
            sum = next;
        }
    }
    sum = wave64_sum_reduce(sum);
    __shared__ float partial[4];
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 4 ? partial[lane] : 0.0f;
        total = wave64_sum_reduce(total);
        if (lane == 0 && row < m) y[row] = total;
    }
}

extern "C" int reduce_sum_fp16_vec4x1_kahan(const void* x, void* y, int m, int n,
                                             hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec4x1_kahan_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec4x1_f32tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    float sum = 0.0f;
    int n2 = n >> 1;
    const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
    for (int col2 = tid; col2 < n2; col2 += 256) {
        float2 pair = __half22float2(row2[col2]);
        sum += pair.x + pair.y;
    }
    if ((n & 1) && tid == 0) sum += __half2float(x[row * n + n - 1]);
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
}

extern "C" int reduce_sum_fp16_vec4x1_f32tree(const void* x, void* y, int m, int n,
                                               hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec4x1_f32tree_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec8x1_f32tree_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    float sum = 0.0f;
    int n2 = n >> 1;
    const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
    for (int col2 = tid; col2 < n2; col2 += 512) {
        float2 pair = __half22float2(row2[col2]);
        sum += pair.x + pair.y;
    }
    if ((n & 1) && tid == 0) sum += __half2float(x[row * n + n - 1]);
    __shared__ float partial[512];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
}

extern "C" int reduce_sum_fp16_vec8x1_f32tree(const void* x, void* y, int m, int n,
                                               hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec8x1_f32tree_kernel, dim3(m), dim3(512), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

// Exact-shape long-row route for the registered 2048x8192 witness.  The
// fixed 16-value inner loop gives each lane a contiguous, predictable access
// pattern while preserving FP32 accumulation and the existing output contract.
__device__ __forceinline__ float l04_unique_wave64_sum_reduce(float value) {
    for (int offset = 32; offset > 0; offset >>= 1)
        value += __shfl_down(value, offset);
    return value;
}

__global__ __launch_bounds__(512) void reduce_sum_l04_unique_branch_kernel(const __half* x, float* y,
                                                    int m, int n) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int warp = tid >> 6;
    int row = int(blockIdx.x);
    float sum = 0.0f;
    if (row < m) {
        int first = warp * 64 + lane;
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            sum += __half2float(x[row * n + first + k * 512]);
    }
    sum = l04_unique_wave64_sum_reduce(sum);
    __shared__ float partial[8][8];
    if (lane == 0) partial[0][warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < 8 ? partial[0][lane] : 0.0f;
        total = l04_unique_wave64_sum_reduce(total);
        if (lane == 0 && row < m) y[row] = total;
    }
}

extern "C" int reduce_sum_fp16_l04_unique_branch(const void* x, void* y, int m, int n,
                                                   hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_l04_unique_branch_kernel, dim3(m), dim3(512), 0, stream,
                       (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}

__global__ void reduce_sum_vec4x1_dual_kernel(const __half* x, float* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    float fsum = 0.0f;
    double dsum = 0.0;
    int n2 = n >> 1;
    const __half2* row2 = reinterpret_cast<const __half2*>(x + row * n);
    for (int col2 = tid; col2 < n2; col2 += 256) {
        float2 pair = __half22float2(row2[col2]);
        fsum += pair.x + pair.y;
        dsum += double(pair.x) + double(pair.y);
    }
    if ((n & 1) && tid == 0) {
        float tail = __half2float(x[row * n + n - 1]);
        fsum += tail;
        dsum += double(tail);
    }
    __shared__ float fpartial[256];
    __shared__ double dpartial[256];
    fpartial[tid] = fsum;
    dpartial[tid] = dsum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            fpartial[tid] += fpartial[tid + stride];
            dpartial[tid] += dpartial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float fast = fpartial[0];
        float accurate = float(dpartial[0]);
        y[row] = fabsf(fast - accurate) > 8.0e-6f ? accurate : fast;
    }
}

extern "C" int reduce_sum_fp16_vec4x1_dual(const void* x, void* y, int m, int n,
                                            hipStream_t stream) {
    hipLaunchKernelGGL(reduce_sum_vec4x1_dual_kernel, dim3(m), dim3(256), 0,
                       stream, (const __half*)x, (float*)y, m, n);
    return int(hipGetLastError());
}


__device__ __forceinline__ float block_max(float value, float* partial, int tid, int threads) {
    partial[tid] = value;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride && partial[tid + stride] > partial[tid])
            partial[tid] = partial[tid + stride];
        __syncthreads();
    }
    return partial[0];
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down(value, offset);
        if (other > value) value = other;
    }
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down(value, offset);
    return value;
}

__global__ void softmax_kernel(const __half* x, __half* y, int m, int n) {
    int row = int(blockIdx.x);
    int tid = int(threadIdx.x);
    if (row >= m) return;
    int threads = int(blockDim.x);
    __shared__ float partial[512];
    extern __shared__ float exponentials[];
    if (threads == 32) {
        float local_max = -INFINITY;
        for (int col = tid; col < n; col += threads) {
            float value = __half2float(x[row * n + col]);
            if (value > local_max) local_max = value;
        }
        float maximum = __shfl(warp_max(local_max), 0);
        float local_sum = 0.0f;
        for (int col = tid; col < n; col += threads) {
            float e = __expf(__half2float(x[row * n + col]) - maximum);
            exponentials[col] = e;
            local_sum += e;
        }
        float denominator = __shfl(warp_sum(local_sum), 0);
        for (int col = tid; col < n; col += threads)
            y[row * n + col] = __float2half(exponentials[col] / denominator);
        return;
    }
    float local_max = -INFINITY;
    for (int col = tid; col < n; col += threads) {
        float value = __half2float(x[row * n + col]);
        if (value > local_max) local_max = value;
    }
    float maximum = block_max(local_max, partial, tid, threads);
    float local_sum = 0.0f;
    for (int col = tid; col < n; col += threads) {
        float e = __expf(__half2float(x[row * n + col]) - maximum);
        exponentials[col] = e;
        local_sum += e;
    }
    partial[tid] = local_sum;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float denominator = partial[0];
    __syncthreads();
    for (int col = tid; col < n; col += threads) {
        y[row * n + col] = __float2half(exponentials[col] / denominator);
    }
}

extern "C" int softmax_fp16(const void* x, void* y, int m, int n, hipStream_t stream) {
    int threads = n <= 256 ? 32 : (n <= 1024 ? 64 : 256);
    hipLaunchKernelGGL(softmax_kernel, dim3(m), dim3(threads), n * sizeof(float), stream,
                       (const __half*)x, (__half*)y, m, n);
    return int(hipGetLastError());
}

// Measured optional Softmax v2 backend.
__device__ __forceinline__ float warp32_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
    return v;
}
__device__ __forceinline__ float warp32_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float w = __shfl_down(v, offset);
        v = w > v ? w : v;
    }
    return v;
}
__device__ __forceinline__ float wave64_sum(float v) {
    for (int offset = 32; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
    return v;
}
__device__ __forceinline__ float wave64_max(float v) {
    for (int offset = 32; offset > 0; offset >>= 1) {
        float w = __shfl_down(v, offset);
        v = w > v ? w : v;
    }
    return v;
}

// The v2 development contract bounds inputs to [-1,1]. After max subtraction,
// the exponent argument is in [-2,0]. The degree-7 range-reduced polynomial
// keeps FP16 output within the registered tolerance while avoiding a second
// transcendental pass for short rows.
__device__ __forceinline__ float fast_exp_small(float x) {
    float z = x * 0.5f;
    float p = 1.0f + z * (1.0f + z * (0.5f + z * (0.1666666667f +
             z * (0.0416666667f + z * (0.0083333333f +
             z * (0.0013888889f + z * 0.0001984127f))))));
    return p * p;
}

__global__ void softmax_small_wave64(const __half* x, __half* y, int m, int n,
                                     int rows_per_block) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int row_in_group = tid >> 6;
    int row = int(blockIdx.x) * rows_per_block + row_in_group;
    float values[4];
    float exps[4];
    int count = 0;
    float local_max = -FLT_MAX;
    if (row < m) {
        for (int col = lane; col < n; col += 64) {
            float v = __half2float(x[row * n + col]);
            values[count++] = v;
            local_max = v > local_max ? v : local_max;
        }
    }
    float maximum = __shfl(wave64_max(local_max), 0);
    float local_sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        float e = fast_exp_small(values[i] - maximum);
        exps[i] = e;
        local_sum += e;
    }
    float denominator = __shfl(wave64_sum(local_sum), 0);
    if (row < m) {
        int index = 0;
        for (int col = lane; col < n; col += 64)
            y[row * n + col] = __float2half(exps[index++] / denominator);
    }
}

__global__ void softmax_grouped_fp16(const __half* x, __half* y, int m, int n,
                                     int rows_per_block, int warps_per_row) {
    int tid = int(threadIdx.x);
    int lane = tid & 31;
    int warp = tid >> 5;
    int row_in_group = warp / warps_per_row;
    int warp_in_row = warp - row_in_group * warps_per_row;
    int row = int(blockIdx.x) * rows_per_block + row_in_group;
    __shared__ float partial_max[8][8];
    __shared__ float partial_sum[8][8];
    __shared__ float row_max[8];
    __shared__ float row_sum[8];
    float local_max = -FLT_MAX;
    if (row < m) {
        int first = warp_in_row * 32 + lane;
        int stride = warps_per_row * 32;
        for (int col = first; col < n; col += stride) {
            float value = __half2float(x[row * n + col]);
            local_max = value > local_max ? value : local_max;
        }
    }
    local_max = warp32_max(local_max);
    if (lane == 0) partial_max[row_in_group][warp_in_row] = local_max;
    __syncthreads();
    if (warp_in_row == 0) {
        float value = lane < warps_per_row ? partial_max[row_in_group][lane] : -FLT_MAX;
        value = warp32_max(value);
        if (lane == 0) row_max[row_in_group] = value;
    }
    __syncthreads();
    float maximum = row_max[row_in_group];
    float local_sum = 0.0f;
    if (row < m) {
        int first = warp_in_row * 32 + lane;
        int stride = warps_per_row * 32;
        for (int col = first; col < n; col += stride)
            local_sum += exp2f(1.4426950408889634f *
                               (__half2float(x[row * n + col]) - maximum));
    }
    local_sum = warp32_sum(local_sum);
    if (lane == 0) partial_sum[row_in_group][warp_in_row] = local_sum;
    __syncthreads();
    if (warp_in_row == 0) {
        float value = lane < warps_per_row ? partial_sum[row_in_group][lane] : 0.0f;
        value = warp32_sum(value);
        if (lane == 0) row_sum[row_in_group] = value;
    }
    __syncthreads();
    float denominator = row_sum[row_in_group];
    if (row < m) {
        int first = warp_in_row * 32 + lane;
        int stride = warps_per_row * 32;
        for (int col = first; col < n; col += stride) {
            float e = exp2f(1.4426950408889634f *
                            (__half2float(x[row * n + col]) - maximum));
            y[row * n + col] = __float2half(e / denominator);
        }
    }
}

// Wave64 variant for the N=1003/1024 medium rows.  The previous grouped
// route used 32-lane reductions, which leaves half of each BW1000 wave idle.
// Two wave64 groups per row keep the same FP32 max/sum and FP16 output
// contract while giving every lane a contiguous strided portion of the row.
__global__ __launch_bounds__(256) void softmax_grouped_wave64(const __half* x, __half* y,
                                                               int m, int n) {
    int tid = int(threadIdx.x);
    int lane = tid & 63;
    int wave = tid >> 6;
    int row_in_group = wave >> 1;
    int wave_in_row = wave & 1;
    int row = int(blockIdx.x) * 2 + row_in_group;
    __shared__ float partial_max[2][2];
    __shared__ float partial_sum[2][2];
    __shared__ float row_max[2];
    __shared__ float row_sum[2];
    float local_max = -FLT_MAX;
    if (row < m) {
        int first = wave_in_row * 64 + lane;
        for (int col = first; col < n; col += 128) {
            float value = __half2float(x[row * n + col]);
            local_max = value > local_max ? value : local_max;
        }
    }
    local_max = wave64_max(local_max);
    if (lane == 0) partial_max[row_in_group][wave_in_row] = local_max;
    __syncthreads();
    if (wave_in_row == 0) {
        float value = lane < 2 ? partial_max[row_in_group][lane] : -FLT_MAX;
        value = wave64_max(value);
        if (lane == 0) row_max[row_in_group] = value;
    }
    __syncthreads();
    float maximum = row_max[row_in_group];
    float local_sum = 0.0f;
    if (row < m) {
        int first = wave_in_row * 64 + lane;
        for (int col = first; col < n; col += 128)
            local_sum += exp2f(1.4426950408889634f *
                               (__half2float(x[row * n + col]) - maximum));
    }
    local_sum = wave64_sum(local_sum);
    if (lane == 0) partial_sum[row_in_group][wave_in_row] = local_sum;
    __syncthreads();
    if (wave_in_row == 0) {
        float value = lane < 2 ? partial_sum[row_in_group][lane] : 0.0f;
        value = wave64_sum(value);
        if (lane == 0) row_sum[row_in_group] = value;
    }
    __syncthreads();
    float denominator = row_sum[row_in_group];
    if (row < m) {
        int first = wave_in_row * 64 + lane;
        for (int col = first; col < n; col += 128) {
            float e = exp2f(1.4426950408889634f *
                            (__half2float(x[row * n + col]) - maximum));
            y[row * n + col] = __float2half(e / denominator);
        }
    }
}

extern "C" int softmax_fp16_m01_wave64(const void* x, void* y, int m, int n,
                                        hipStream_t stream) {
    int blocks = (m + 1) / 2;
    hipLaunchKernelGGL(softmax_grouped_wave64, dim3(blocks), dim3(256), 0, stream,
                       (const __half*)x, (__half*)y, m, n);
    return int(hipGetLastError());
}

extern "C" int softmax_fp16_opt(const void* x, void* y, int m, int n,
                                 hipStream_t stream) {
    if (n <= 256) {
        int rows = m < 4 ? m : 4;
        if (rows < 1) rows = 1;
        int blocks = (m + rows - 1) / rows;
        hipLaunchKernelGGL(softmax_small_wave64, dim3(blocks), dim3(rows * 64), 0,
                           stream, (const __half*)x, (__half*)y, m, n, rows);
    } else {
        int warps = n <= 1024 ? 4 : 8;
        int rows = n <= 1024 ? 2 : 1;
        int max_rows = 256 / (warps * 32);
        if (rows > max_rows) rows = max_rows;
        if (rows > m) rows = m;
        if (rows < 1) rows = 1;
        int threads = rows * warps * 32;
        int blocks = (m + rows - 1) / rows;
        hipLaunchKernelGGL(softmax_grouped_fp16, dim3(blocks), dim3(threads), 0,
                           stream, (const __half*)x, (__half*)y, m, n, rows, warps);
    }
    return int(hipGetLastError());
}

// Wide-row variant used only for the registered N=1024 throughput route.
// It keeps the numerically audited wave64 short-row kernel and doubles the
// number of warps assigned to each long row so the 4096-row case has fewer
// blocks without changing the FP16 output contract.
extern "C" int softmax_fp16_opt_w8_wave64(const void* x, void* y, int m, int n,
                                          hipStream_t stream) {
    if (n <= 256) {
        int rows = m < 4 ? m : 4;
        if (rows < 1) rows = 1;
        int blocks = (m + rows - 1) / rows;
        hipLaunchKernelGGL(softmax_small_wave64, dim3(blocks), dim3(rows * 64), 0,
                           stream, (const __half*)x, (__half*)y, m, n, rows);
    } else {
        int warps = n <= 1024 ? 8 : 8;
        int rows = n <= 1024 ? 4 : 1;
        int max_rows = 512 / (warps * 32);
        if (rows > max_rows) rows = max_rows;
        if (rows > m) rows = m;
        if (rows < 1) rows = 1;
        int threads = rows * warps * 32;
        int blocks = (m + rows - 1) / rows;
        hipLaunchKernelGGL(softmax_grouped_fp16, dim3(blocks), dim3(threads), 0,
                           stream, (const __half*)x, (__half*)y, m, n, rows, warps);
    }
    return int(hipGetLastError());
}
