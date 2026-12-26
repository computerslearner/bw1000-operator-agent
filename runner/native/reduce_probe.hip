// Matched read and reduction controls, independent of the production candidate.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { auto e = (expr); if (e != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(e)); exit(2); } } while (0)

using vec8 = _Float16 __attribute__((ext_vector_type(8)));

template<int N, int Mode>
__global__ void probe(const _Float16* __restrict__ x, float* y) {
    const int t = threadIdx.x;
    x += blockIdx.x * N;
    float partial[8] = {};
    #pragma unroll
    for (int i = 0; i < N; i += 1024) {
        if constexpr (Mode == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                partial[j] += float(x[i + j * 128 + t]);
        } else {
            vec8 a = *reinterpret_cast<const vec8*>(x + i + 8 * t);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                partial[j] += float(a[j]);
        }
    }
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) s += partial[j];
    if constexpr (Mode < 2) {
        y[blockIdx.x * 128 + t] = s;
    } else {
        #pragma unroll
        for (int d = 32; d; d >>= 1) s += __shfl_down(s, d, 64);
        if constexpr (Mode == 2) {
            if (t % 64 == 0) y[blockIdx.x * 2 + t / 64] = s;
        } else {
            __shared__ float other;
            if (t == 64) other = s;
            __syncthreads();
            if (t == 0) y[blockIdx.x] = s + other;
        }
    }
}

template<int N, int Mode>
void measure(const _Float16* x, float* y, hipEvent_t start, hipEvent_t stop) {
    constexpr int count = Mode < 2 ? 128 : Mode == 2 ? 2 : 1;
    std::vector<float> result(2048 * count);
    CHECK(hipMemset(y, 0xff, result.size() * sizeof(float)));
    for (int i = 0; i < 20; ++i) probe<N, Mode><<<2048,128>>>(x, y);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(result.data(), y, result.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (float v : result) if (v != N / count) exit(3);
    CHECK(hipEventRecord(start));
    for (int i = 0; i < 100; ++i) probe<N, Mode><<<2048,128>>>(x, y);
    CHECK(hipGetLastError());
    CHECK(hipEventRecord(stop));
    CHECK(hipEventSynchronize(stop));
    float ms;
    CHECK(hipEventElapsedTime(&ms, start, stop));
    printf("PROBE %d %d %.6f\n", N, Mode, ms * 10);
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 64) return 4;
    std::vector<_Float16> input(2048 * 8192, 1);
    _Float16* x;
    float* y;
    CHECK(hipMalloc(&x, input.size() * sizeof(_Float16)));
    CHECK(hipMalloc(&y, 2048 * 128 * sizeof(float)));
    CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    using Fn = void (*)(const _Float16*, float*, hipEvent_t, hipEvent_t);
    Fn tests[] = {measure<4096,0>, measure<8192,0>, measure<4096,1>, measure<8192,1>,
                  measure<4096,2>, measure<8192,2>, measure<4096,3>, measure<8192,3>};
    for (int round = 0; round < 9; ++round)
        for (int i = 0; i < 8; ++i) tests[(round + i) % 8](x, y, a, b);
    CHECK(hipEventDestroy(a));
    CHECK(hipEventDestroy(b));
    CHECK(hipFree(x));
    CHECK(hipFree(y));
}
