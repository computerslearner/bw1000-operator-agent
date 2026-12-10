#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ float expand(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ uint16_t rounded(float x) {
    const uint32_t u = __float_as_uint(x);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

__global__ void normalized(const uint16_t* x, const uint16_t* g, uint16_t* y, float eps) {
    constexpr int n = 3584;
    int t = threadIdx.x;
    size_t base = size_t(blockIdx.x) * n;
    __shared__ float partial[512];
    // Match the contiguous FP32 mean reduction in the installed ATen Reduce.cuh.
    float sum;
    for (int logical = t; logical < 512; logical += 256) {
        float acc[4] = {};
        for (int col = 4 * logical; col < n; col += 512 * 4) {
            for (int j = 0; j < 4; ++j) {
                float xj = expand(x[base + col + j]);
                acc[j] += xj * xj;
            }
        }
        sum = ((acc[0] + acc[1]) + acc[2]) + acc[3];
        partial[logical] = sum;
    }
    __syncthreads();
    sum = partial[t];
    for (int offset = 256; offset >= 64; offset >>= 1) {
        __syncthreads();
        if (t < offset) {
            sum += partial[t + offset];
            partial[t] = sum;
        }
    }
    if (t < 64) {
        for (int offset = 1; offset < 64; offset <<= 1)
            sum += __shfl_down(sum, offset, 64);
        if (t == 0) {
            float mean = sum * (1.0f / float(n));
            float a = mean + eps;
            partial[0] = float(1.0 / sqrt(double(a)));
        }
    }
    __syncthreads();
    const float inv = partial[0];
    for (int col = t; col < n; col += 256) {
        uint16_t norm = rounded(expand(x[base + col]) * inv);
        y[base + col] = rounded(expand(g[col]) * expand(norm));
    }
}

extern "C" int qwen_decode_ordered_launch(const uint16_t* x, const uint16_t* gamma, uint16_t* y, int m,
                            float eps, hipStream_t stream) {
    if (m != 1) return hipErrorInvalidValue;
    normalized<<<m, 256, 0, stream>>>(x, gamma, y, eps);
    return hipGetLastError();
}

