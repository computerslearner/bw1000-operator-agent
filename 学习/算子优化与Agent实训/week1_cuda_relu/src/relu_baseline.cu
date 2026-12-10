// Week 1 CUDA ReLU baseline: one thread handles one FP32 element.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <vector>

#define CUDA_OK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(1); \
    } \
} while (0)

__global__ void relu_kernel(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] > 0.0f ? x[i] : 0.0f;
    }
}

void write_array(std::ofstream& out, const std::vector<float>& values) {
    out << '[' << std::setprecision(9);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ',';
        out << values[i];
    }
    out << ']';
}

int main(int argc, char** argv) {
    const char* output_path = argc > 1 ? argv[1] : "results/baseline.json";
    constexpr int block = 256;
    constexpr int sizes[] = {31, 32, 33, 1000, 1003};

    CUDA_OK(cudaSetDevice(0));
    cudaDeviceProp properties{};
    CUDA_OK(cudaGetDeviceProperties(&properties, 0));

    std::ofstream output(output_path);
    if (!output) {
        std::fprintf(stderr, "cannot open output: %s\n", output_path);
        return 1;
    }
    output << "{\"kind\":\"cuda_relu_baseline\",\"device\":\""
           << properties.name << "\",\"device_index\":0,\"block\":" << block
           << ",\"dtype\":\"float32\",\"cases\":[";

    for (int case_index = 0; case_index < 5; ++case_index) {
        const int n = sizes[case_index];
        std::vector<float> x(n), y(n);
        for (int i = 0; i < n; ++i) x[i] = static_cast<float>(i % 11 - 5);

        float* dx = nullptr;
        float* dy = nullptr;
        CUDA_OK(cudaMalloc(&dx, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&dy, n * sizeof(float)));
        CUDA_OK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        const int grid = (n + block - 1) / block;
        relu_kernel<<<grid, block>>>(dx, dy, n);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < n; ++i) {
            const float expected = x[i] > 0.0f ? x[i] : 0.0f;
            if (y[i] != expected) {
                std::fprintf(stderr, "correctness failure: n=%d i=%d\n", n, i);
                return 2;
            }
        }

        if (case_index != 0) output << ',';
        output << "{\"n\":" << n << ",\"input\":";
        write_array(output, x);
        output << ",\"output\":";
        write_array(output, y);
        output << '}';

        CUDA_OK(cudaFree(dx));
        CUDA_OK(cudaFree(dy));
        std::printf("N=%d passed (grid=%d, block=%d)\n", n, grid, block);
    }

    output << "]}\n";
    std::printf("baseline passed: device=%s, output=%s\n", properties.name, output_path);
    return 0;
}
