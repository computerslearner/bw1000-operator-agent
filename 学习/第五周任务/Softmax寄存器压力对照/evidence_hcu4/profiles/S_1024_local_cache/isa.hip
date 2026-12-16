#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(256) main_cache_kernel(half_t* __restrict__ X, half_t* __restrict__ Y) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  half_t X_local_cast[4];
  float buf[4];
  float row_max[1];
  float row_sum[1];
  half_t Y_local_cast_1[4];
  *(uint2*)(X_local_cast + 0) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(X), ((((int)blockIdx.x) * 1024) + (((int)threadIdx.x) * 4)), true, 524288).get());
  float4 __1;
  uint2 v_ = *(uint2*)(X_local_cast + 0);
  __1.x = (float)(((half2*)(&(v_.x)))->x);
  __1.y = (float)(((half2*)(&(v_.x)))->y);
  __1.z = (float)(((half2*)(&(v_.y)))->x);
  __1.w = (float)(((half2*)(&(v_.y)))->y);
  *(float4*)(buf + 0) = __1;
  row_max[0] = -HUGE_VALF;
  #pragma unroll
  for (int rv = 0; rv < 4; ++rv) {
    row_max[0] = max(row_max[0], buf[rv]);
  }
  row_max[0] = tl::AllReduce<tl::MaxOp, 256, 1, 0>::run(row_max[0], (&(((float*)workspace_1)[0])));
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    buf[i] = expf((buf[i] - row_max[0]));
  }
  row_sum[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 4; ++rv_1) {
    row_sum[0] = (row_sum[0] + buf[rv_1]);
  }
  __syncthreads();
  row_sum[0] = tl::AllReduce<tl::SumOp, 256, 1, 0>::run(row_sum[0], (&(((float*)workspace)[0])));
  uint2 __2;
  float4 __3;
    float4 v__1 = *(float4*)(buf + 0);
    float4 v__2 = make_float4(row_sum[0], row_sum[0], row_sum[0], row_sum[0]);
    __3.x = (v__1.x/v__2.x);
    __3.y = (v__1.y/v__2.y);
    __3.z = (v__1.z/v__2.z);
    __3.w = (v__1.w/v__2.w);
  *((half_t*)(&(((half2*)(&(__2.x)))->x))) = (half_t)(__3.x);
  *((half_t*)(&(((half2*)(&(__2.x)))->y))) = (half_t)(__3.y);
  *((half_t*)(&(((half2*)(&(__2.y)))->x))) = (half_t)(__3.z);
  *((half_t*)(&(((half2*)(&(__2.y)))->y))) = (half_t)(__3.w);
  *(uint2*)(Y_local_cast_1 + 0) = __2;
  tl::hcu_buffer_store<half_t, 4, false>(tl::bit_cast<tl::thread_buffer<half_t, 4>>(*(uint2*)(Y_local_cast_1 + 0)), reinterpret_cast<half_t*>(Y), ((((int)blockIdx.x) * 1024) + (((int)threadIdx.x) * 4)), true, 524288);
}

