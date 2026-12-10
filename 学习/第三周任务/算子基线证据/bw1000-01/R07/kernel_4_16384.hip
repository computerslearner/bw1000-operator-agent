#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) main_kernel(float* __restrict__ X, float* __restrict__ Y) {
  float partial[2];
  float total[1];
  extern __shared__ __align__(1024) float workspace[];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(partial + 0) = make_float2(broadcast_var, broadcast_var);
  for (int tile = 0; tile < 64; ++tile) {
    float2 __1;
      float2 v_ = *(float2*)(partial + 0);
      float2 v__1 = *(float2*)&(tl::hcu_buffer_load<float, 2, false>(reinterpret_cast<const float*>(X), (((((int)blockIdx.x) * 16384) + (tile * 256)) + (((int)threadIdx.x) * 2)), true, 65536).get());
      __1.x = (v_.x+v__1.x);
      __1.y = (v_.y+v__1.y);
    *(float2*)(partial + 0) = __1;
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + partial[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(workspace[0])));
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total[0]), reinterpret_cast<float*>(Y), ((int)blockIdx.x), true, 4);
}

