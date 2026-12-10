#include <hip/hip_runtime.h>

// All threads run the same count. The seed varies across lanes and chains.
// Multiplier and addend are launch arguments, which keeps the FMA in device code.
template<int Chains>
__global__ void fp32_chains(float *out, int iterations, float multiplier, float addend) {
    unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    float accum[Chains];
    #pragma unroll
    for (int j = 0; j < Chains; ++j)
        accum[j] = float((lane & 15) + j);
    // The host checks that iterations is a multiple of eight.
    for (int base = 0; base < iterations; base += 8) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            #pragma unroll
            for (int j = 0; j < Chains; ++j)
                // Keep the scalar FP32 instruction path even for adjacent chains.
                asm volatile("v_fma_f32 %0, %0, %1, %2"
                             : "+v"(accum[j]) : "s"(multiplier), "v"(addend));
        }
    }
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < Chains; ++j)
        sum += accum[j];
    out[lane] = sum;
}

extern "C" int launch_fma(float *out, int grid, int iterations, int chains,
                          float multiplier, float addend, hipStream_t stream) {
    if (grid <= 0 || iterations <= 0 || iterations % 8)
        return int(hipErrorInvalidValue);
    #define LAUNCH(C) hipLaunchKernelGGL(fp32_chains<C>, dim3(grid), dim3(256), 0, stream, out, iterations, multiplier, addend)
    switch (chains) {
        case 1: LAUNCH(1); break;
        case 4: LAUNCH(4); break;
        case 8: LAUNCH(8); break;
        case 16: LAUNCH(16); break;
        default: return int(hipErrorInvalidValue);
    }
    #undef LAUNCH
    return int(hipGetLastError());
}
