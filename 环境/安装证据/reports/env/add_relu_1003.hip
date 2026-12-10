#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) main_kernel(float* __restrict__ A, float* __restrict__ B, float* __restrict__ C) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if ((((((int)blockIdx.x) * 256) + (i * 128)) + ((int)threadIdx.x)) < 1003) {
      tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(max((A[(((((int)blockIdx.x) * 256) + (i * 128)) + ((int)threadIdx.x))] + B[(((((int)blockIdx.x) * 256) + (i * 128)) + ((int)threadIdx.x))]), 0.000000e+00f)), reinterpret_cast<float*>(C), (((((int)blockIdx.x) * 256) + (i * 128)) + ((int)threadIdx.x)), true, 1003);
    }
  }
}

