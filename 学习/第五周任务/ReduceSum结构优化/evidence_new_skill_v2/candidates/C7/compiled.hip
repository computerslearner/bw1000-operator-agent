### R05
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) main_parent_kernel(float* __restrict__ X, float* __restrict__ Y) {
  float partial[2];
  float total[1];
  extern __shared__ __align__(1024) float workspace[];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(partial + 0) = make_float2(broadcast_var, broadcast_var);
  for (int tile = 0; tile < 17; ++tile) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if ((((tile * 256) + (i * 128)) + ((int)threadIdx.x)) < 4097) {
        partial[i] = (partial[i] + X[(((tile * 256) + (i * 128)) + ((int)threadIdx.x))]);
      }
    }
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + partial[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(workspace[0])));
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total[0]), reinterpret_cast<float*>(Y), 0, true, 1);
}


### R06
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) main_parent_kernel(float* __restrict__ X, float* __restrict__ Y) {
  float partial[2];
  float total[1];
  extern __shared__ __align__(1024) float workspace[];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(partial + 0) = make_float2(broadcast_var, broadcast_var);
  for (int tile = 0; tile < 17; ++tile) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if ((((tile * 256) + (i * 128)) + ((int)threadIdx.x)) < 4097) {
        partial[i] = (partial[i] + X[((((((int)blockIdx.x) * 4097) + (tile * 256)) + (i * 128)) + ((int)threadIdx.x))]);
      }
    }
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + partial[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(workspace[0])));
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total[0]), reinterpret_cast<float*>(Y), ((int)blockIdx.x), true, 128);
}


### R07
wrapper:function