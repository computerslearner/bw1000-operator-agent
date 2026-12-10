#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void mm_scalar_tiled_fp16(const half* __restrict__ a,
                                     const half* __restrict__ b,
                                     half* __restrict__ c,
                                     int m, int k, int n) {
    int i = blockIdx.y * 16 + threadIdx.y;
    int j = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    __shared__ float left[16][16];
    __shared__ float right[16][16];
    for (int start = 0; start < k; start += 16) {
        int ak = start + threadIdx.x;
        int bk = start + threadIdx.y;
        left[threadIdx.y][threadIdx.x] = (i < m && ak < k) ? __half2float(a[i * k + ak]) : 0.0f;
        right[threadIdx.y][threadIdx.x] = (bk < k && j < n) ? __half2float(b[bk * n + j]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            acc = fmaf(left[threadIdx.y][l], right[l][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (i < m && j < n) {
        c[i * n + j] = __float2half_rn(acc);
    }
}

extern "C" int launch_scalar_tiled_fp16(int m, int k, int n,
                                        const void* a, const void* b, void* c,
                                        hipStream_t s) {
    dim3 grid((n + 15) / 16, (m + 15) / 16);
    dim3 block(16, 16);
    mm_scalar_tiled_fp16<<<grid, block, 0, s>>>((const half*)a, (const half*)b, (half*)c, m, k, n);
    return (int)hipGetLastError();
}
