#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
