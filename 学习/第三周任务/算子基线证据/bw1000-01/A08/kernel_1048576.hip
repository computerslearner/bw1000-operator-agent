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
  float broadcast_var = 0.000000e+00f;
  float2 __1;
    float2 __2;
      float2 v_ = *(float2*)&(tl::hcu_buffer_load<float, 2, false>(reinterpret_cast<const float*>(A), ((((int)blockIdx.x) * 256) + (((int)threadIdx.x) * 2)), true, 1048576).get());
      float2 v__1 = *(float2*)&(tl::hcu_buffer_load<float, 2, false>(reinterpret_cast<const float*>(B), ((((int)blockIdx.x) * 256) + (((int)threadIdx.x) * 2)), true, 1048576).get());
      __2.x = (v_.x+v__1.x);
      __2.y = (v_.y+v__1.y);
    float2 v__2 = make_float2(broadcast_var, broadcast_var);
    __1.x = max(__2.x, v__2.x);
    __1.y = max(__2.y, v__2.y);
  tl::hcu_buffer_store<float, 2, false>(tl::bit_cast<tl::thread_buffer<float, 2>>(__1), reinterpret_cast<float*>(C), ((((int)blockIdx.x) * 256) + (((int)threadIdx.x) * 2)), true, 1048576);
}

