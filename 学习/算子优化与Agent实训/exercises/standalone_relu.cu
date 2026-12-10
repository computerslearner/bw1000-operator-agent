#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <initializer_list>

#define CUDA_OK(call) do {                              \
    auto s = (call);                                   \
    if (s != cudaSuccess) {                             \
        std::fprintf(stderr, "%s\n", cudaGetErrorString(s)); \
        std::exit(1);                                  \
    }                                                  \
} while (0)

// 在 GPU 上执行：每个线程处理一个元素。
__global__ void relu_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}

// 在 CPU 上执行：准备数据、启动内核、检查结果。
int main() {
    for (int block : {64, 128, 256}) {
        for (int n : {31, 32, 33, 1000, 1003}) {
            std::vector<float> x(n), y(n);

            for (int i = 0; i < n; ++i) {
                x[i] = float(i % 11 - 5);
            }

            float *dx, *dy;
            size_t bytes = n * sizeof(float);

            CUDA_OK(cudaMalloc(&dx, bytes));
            CUDA_OK(cudaMalloc(&dy, bytes));

            CUDA_OK(cudaMemcpy(
                dx, x.data(), bytes, cudaMemcpyHostToDevice
            ));

            int grid = (n + block - 1) / block;

            relu_kernel<<<grid, block>>>(dx, dy, n);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());

            CUDA_OK(cudaMemcpy(
                y.data(), dy, bytes, cudaMemcpyDeviceToHost
            ));

            for (int i = 0; i < n; ++i) {
                float expected = x[i] > 0.0f ? x[i] : 0.0f;

                if (y[i] != expected) {
                    std::fprintf(
                        stderr,
                        "FAILED: block=%d n=%d i=%d got=%g expected=%g\n",
                        block, n, i, y[i], expected
                    );
                    CUDA_OK(cudaFree(dx));
                    CUDA_OK(cudaFree(dy));
                    return 2;
                }
            }

            CUDA_OK(cudaFree(dx));
            CUDA_OK(cudaFree(dy));

            std::printf("block=%d N=%d passed\n", block, n);
        }
    }

    return 0;
}