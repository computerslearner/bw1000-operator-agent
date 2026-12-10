// 第4课：正确/错误的同步位置对照。仅通过 run_reduce_sum_sync_demo.py 有超时地运行。
// 不修改 cuda_ops.cu；错误版本只交给 Compute Sanitizer 的 synccheck。
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_OK(call) do { cudaError_t s = (call); if (s != cudaSuccess) { \
    std::fprintf(stderr, "%s\n", cudaGetErrorString(s)); std::exit(1); } } while (0)

template <bool BadSync>
__global__ void sum_row(const float* x, float* y, int cols) {
    extern __shared__ float partial[];
    int t = threadIdx.x;
    float local = 0.0f;
    for (int col = t; col < cols; col += blockDim.x) local += x[col];
    partial[t] = local;
    __syncthreads();

    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if constexpr (BadSync) {
            if (t < step) {
                partial[t] += partial[t + step];
                // 故意错误：只有部分线程到达块屏障。
                __syncthreads();
            }
        } else {
            if (t < step) partial[t] += partial[t + step];
            // 正确：本轮所有线程在同一个位置同步。
            __syncthreads();
        }
    }
    if (t == 0) y[0] = partial[0];
}

__global__ void rounding_order(const float* x, float* y) {
    // __fadd_rn 明确每次执行 FP32 round-to-nearest 加法，固定括号顺序。
    // 运行时从显存读入，避免编译器提前把常量表达式算完。
    float a = x[0], b = x[1], c = x[2];
    y[0] = __fadd_rn(__fadd_rn(a, b), c);
    y[1] = __fadd_rn(__fadd_rn(a, c), b);
}

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "good") && std::strcmp(argv[1], "bad"))) {
        std::fprintf(stderr, "usage: demo good|bad; bad requires timed synccheck\n");
        return 2;
    }
    bool bad = std::strcmp(argv[1], "bad") == 0;
    constexpr int cols = 33;
    constexpr int block = 64;
    std::vector<float> x(cols);
    for (int i = 0; i < cols; ++i) x[i] = float(i + 1);
    float *dx, *dy;
    CUDA_OK(cudaMalloc(&dx, cols * sizeof(float)));
    CUDA_OK(cudaMalloc(&dy, 2 * sizeof(float)));
    CUDA_OK(cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
    std::printf("launch mode=%s cols=%d block=%d\n", argv[1], cols, block);
    std::fflush(stdout);
    if (bad) sum_row<true><<<1, block, block * sizeof(float)>>>(dx, dy, cols);
    else sum_row<false><<<1, block, block * sizeof(float)>>>(dx, dy, cols);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    float sum;
    CUDA_OK(cudaMemcpy(&sum, dy, sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("sum=%.0f expected=561\n", sum);
    if (sum != 561.0f) return 3;
    if (!bad) {
        float order_input[3] = {100000000.0f, 1.0f, -100000000.0f};
        CUDA_OK(cudaMemcpy(dx, order_input, sizeof(order_input), cudaMemcpyHostToDevice));
        rounding_order<<<1, 1>>>(dx, dy);
        CUDA_OK(cudaGetLastError());
        float result[2];
        CUDA_OK(cudaMemcpy(result, dy, sizeof(result), cudaMemcpyDeviceToHost));
        std::printf("FP32 ((1e8+1)+(-1e8))=%.0f; ((1e8+(-1e8))+1)=%.0f\n", result[0], result[1]);
        if (result[0] != 0.0f || result[1] != 1.0f) return 4;
    }
    CUDA_OK(cudaFree(dx));
    CUDA_OK(cudaFree(dy));
    return 0;
}
