
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(128) gemm_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* left = ((void*)((char*)buf_dyn_shmem + 0));
  void* right = ((void*)((char*)buf_dyn_shmem + 4096));
  float acc[32];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int bk = 0; bk < 32; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 4; ++i_1) {
      *(uint2*)(((half_t*)left) + (((i_1 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), (((((((int)blockIdx.y) * 65536) + (i_1 * 16384)) + ((((int)threadIdx.x) >> 3) * 1024)) + (bk * 32)) + ((((int)threadIdx.x) & 7) * 4)), true, 1048576).get());
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 4; ++i_2) {
      *(uint2*)(((half_t*)right) + (((i_2 * 512) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_2 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), (((((bk * 32768) + (i_2 * 8192)) + ((((int)threadIdx.x) >> 4) * 1024)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)), true, 1048576).get());
    }
    {
      half_t A_local[8];
      half_t B_local[16];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_3 = 0; i_3 < 2; ++i_3) {
          *(uint2*)(A_local + (i_3 * 4)) = *(uint2*)(((half_t*)left) + (((((((int)threadIdx.x) >> 6) * 1024) + (i_3 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
        }
        for (int j = 0; j < 4; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = ((half_t*)right)[(((((ki * 1024) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id * 64)) + ((((j * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id)) * 4)) + (((int)threadIdx.x) & 3))];
          }
        }
        for (int i_4 = 0; i_4 < 2; ++i_4) {
          for (int j_1 = 0; j_1 < 4; ++j_1) {
            *(((float32x4*)acc) + ((i_4 * 4) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local) + i_4), *(((float16x4*)B_local) + j_1), *(((float32x4*)acc) + ((i_4 * 4) + j_1)));
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 32; ++i_5) {
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_5])), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 65536) + ((((int)threadIdx.x) >> 6) * 32768)) + ((i_5 >> 4) * 16384)) + ((((int)threadIdx.x) & 15) * 1024)) + (((int)blockIdx.x) * 64)) + ((i_5 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 1048576);
  }
}

