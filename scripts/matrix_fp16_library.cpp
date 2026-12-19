#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <math.h>

extern "C" int create_gemm_fp16(void** handle) {
    return int(rocblas_create_handle((rocblas_handle*)handle));
}

extern "C" int destroy_gemm_fp16(void* handle) {
    return int(rocblas_destroy_handle((rocblas_handle)handle));
}

// FP16 input and output with FP32 accumulation.  The output pointer is the
// caller-provided FP16 tensor, so the runner does not need an intermediate
// conversion or an extra copy after the library call.
extern "C" int mixed_gemm_fp16(void* handle, const void* a, const void* b, void* c,
                               int m, int n, int k, hipStream_t stream, unsigned flags) {
    auto h = (rocblas_handle)handle;
    auto status = rocblas_set_stream(h, stream);
    if (status) return int(status);
    float alpha = 1.0f;
    float beta = 0.0f;
    return int(rocblas_gemm_ex(
        h, rocblas_operation_none, rocblas_operation_none,
        n, m, k, &alpha,
        b, rocblas_datatype_f16_r, n,
        a, rocblas_datatype_f16_r, k,
        &beta,
        c, rocblas_datatype_f16_r, n,
        c, rocblas_datatype_f16_r, n,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, flags));
}

// Explicit rocBLAS solution-index entry point for the compact M03 geometry.
// The ordinary path remains unchanged.  The solution index is selected by
// the controller only after the candidate has passed correctness.
extern "C" int mixed_gemm_fp16_solution(void* handle, const void* a, const void* b,
                                         void* c, int m, int n, int k,
                                         hipStream_t stream, unsigned flags,
                                         unsigned solution_index) {
    auto h = (rocblas_handle)handle;
    auto status = rocblas_set_stream(h, stream);
    if (status) return int(status);
    float alpha = 1.0f;
    float beta = 0.0f;
    return int(rocblas_gemm_ex(
        h, rocblas_operation_none, rocblas_operation_none,
        n, m, k, &alpha,
        b, rocblas_datatype_f16_r, n,
        a, rocblas_datatype_f16_r, k,
        &beta,
        c, rocblas_datatype_f16_r, n,
        c, rocblas_datatype_f16_r, n,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, solution_index, flags));
}

__global__ void bias_silu_inplace(__half* c, const __half* bias, int m, int n) {
    int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    int total = m * n;
    if (idx >= total) return;
    int col = idx - (idx / n) * n;
    float x = __half2float(c[idx]) + __half2float(bias[col]);
    float y = x / (1.0f + expf(-x));
    c[idx] = __float2half(y);
}

extern "C" int create_gemm_fused_fp16(void** handle) {
    return int(rocblas_create_handle((rocblas_handle*)handle));
}

extern "C" int destroy_gemm_fused_fp16(void* handle) {
    return int(rocblas_destroy_handle((rocblas_handle)handle));
}

extern "C" int mixed_gemm_bias_silu_fp16(void* handle, const void* a, const void* b,
                                           void* c, const void* bias, int m, int n, int k,
                                           hipStream_t stream, unsigned flags) {
    auto h = (rocblas_handle)handle;
    auto status = rocblas_set_stream(h, stream);
    if (status) return int(status);
    float alpha = 1.0f;
    float beta = 0.0f;
    status = rocblas_gemm_ex(
        h, rocblas_operation_none, rocblas_operation_none,
        n, m, k, &alpha,
        b, rocblas_datatype_f16_r, n,
        a, rocblas_datatype_f16_r, k,
        &beta,
        c, rocblas_datatype_f16_r, n,
        c, rocblas_datatype_f16_r, n,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, flags);
    if (status) return int(status);
    int threads = 256;
    int blocks = (m * n + threads - 1) / threads;
    hipLaunchKernelGGL(bias_silu_inplace, dim3(blocks), dim3(threads), 0, stream,
                       (__half*)c, (const __half*)bias, m, n);
    return int(hipGetLastError());
}
