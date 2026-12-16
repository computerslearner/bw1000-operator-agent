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
  float buf[64];
  half_t X_local_cast[8];
  float row_max[1];
  float row_sum[1];
  half_t Y_local_cast_1[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    *(uint4*)(X_local_cast + 0) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(X), (((((int)blockIdx.x) * 16384) + (i * 2048)) + (((int)threadIdx.x) * 8)), true, 4194304).get());
    for (int vec = 0; vec < 2; ++vec) {
      float4 __1;
      uint2 v_ = *(uint2*)(X_local_cast + (vec * 4));
      __1.x = (float)(((half2*)(&(v_.x)))->x);
      __1.y = (float)(((half2*)(&(v_.x)))->y);
      __1.z = (float)(((half2*)(&(v_.y)))->x);
      __1.w = (float)(((half2*)(&(v_.y)))->y);
      *(float4*)(buf + ((i * 8) + (vec * 4))) = __1;
    }
  }
  row_max[0] = -HUGE_VALF;
  #pragma unroll
  for (int rv = 0; rv < 64; ++rv) {
    row_max[0] = max(row_max[0], buf[(((rv & 7) * 8) + (rv >> 3))]);
  }
  row_max[0] = tl::AllReduce<tl::MaxOp, 256, 1, 0>::run(row_max[0], (&(((float*)workspace_1)[0])));
  #pragma unroll
  for (int i_1 = 0; i_1 < 64; ++i_1) {
    buf[i_1] = expf((buf[i_1] - row_max[0]));
  }
  row_sum[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 64; ++rv_1) {
    row_sum[0] = (row_sum[0] + buf[(((rv_1 & 7) * 8) + (rv_1 >> 3))]);
  }
  __syncthreads();
  row_sum[0] = tl::AllReduce<tl::SumOp, 256, 1, 0>::run(row_sum[0], (&(((float*)workspace)[0])));
  #pragma unroll
  for (int i_2 = 0; i_2 < 8; ++i_2) {
    for (int vec_1 = 0; vec_1 < 2; ++vec_1) {
      uint2 __2;
      float4 __3;
        float4 v__1 = *(float4*)(buf + ((i_2 * 8) + (vec_1 * 4)));
        float4 v__2 = make_float4(row_sum[0], row_sum[0], row_sum[0], row_sum[0]);
        __3.x = (v__1.x/v__2.x);
        __3.y = (v__1.y/v__2.y);
        __3.z = (v__1.z/v__2.z);
        __3.w = (v__1.w/v__2.w);
      *((half_t*)(&(((half2*)(&(__2.x)))->x))) = (half_t)(__3.x);
      *((half_t*)(&(((half2*)(&(__2.x)))->y))) = (half_t)(__3.y);
      *((half_t*)(&(((half2*)(&(__2.y)))->x))) = (half_t)(__3.z);
      *((half_t*)(&(((half2*)(&(__2.y)))->y))) = (half_t)(__3.w);
      *(uint2*)(Y_local_cast_1 + (vec_1 * 4)) = __2;
    }
    tl::hcu_buffer_store<half_t, 8, false>(tl::bit_cast<tl::thread_buffer<half_t, 8>>(*(uint4*)(Y_local_cast_1 + 0)), reinterpret_cast<half_t*>(Y), (((((int)blockIdx.x) * 16384) + (i_2 * 2048)) + (((int)threadIdx.x) * 8)), true, 4194304);
  }
}

