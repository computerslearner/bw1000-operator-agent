#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void small_matmul_kernel(const __half* a, const __half* b, __half* c,
                                    int m, int n, int k) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    int total = m * n;
    if (idx >= total) return;
    int row = idx / n;
    int col = idx - row * n;
    float sum = 0.0f;
    for (int t = 0; t < k; ++t)
        sum += __half2float(a[row * k + t]) * __half2float(b[t * n + col]);
    c[idx] = __float2half(sum);
}

extern "C" int small_matmul_fp16(const void* a, const void* b, void* c,
                                  int m, int n, int k, hipStream_t stream) {
    int threads = 256;
    int blocks = (m * n + threads - 1) / threads;
    hipLaunchKernelGGL(small_matmul_kernel, dim3(blocks), dim3(threads), 0, stream,
                       (const __half*)a, (const __half*)b, (__half*)c, m, n, k);
    return int(hipGetLastError());
}
