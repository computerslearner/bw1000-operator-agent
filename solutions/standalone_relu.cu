// 第 2 课最小独立程序：nvcc -O2 -o temp/relu solutions/standalone_relu.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CUDA_OK(call) do { auto s = (call); if (s != cudaSuccess) { \
  std::fprintf(stderr, "%s\n", cudaGetErrorString(s)); std::exit(1); } } while (0)

__global__ void relu(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] > 0 ? x[i] : 0;
}

int main() {
    for (int n : {31, 32, 33, 1000, 1003}) {
        std::vector<float> x(n), y(n);
        for (int i = 0; i < n; ++i) x[i] = float(i % 11 - 5);
        float *dx, *dy;
        CUDA_OK(cudaMalloc(&dx, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dy, n * sizeof(float)));
        CUDA_OK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        relu<<<(n + 255) / 256, 256>>>(dx, dy, n);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) if (y[i] != (x[i] > 0 ? x[i] : 0)) return 2;
        CUDA_OK(cudaFree(dx)); CUDA_OK(cudaFree(dy));
        std::printf("N=%d passed\n", n);
    }
}
