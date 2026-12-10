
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

extern "C" __global__ void __launch_bounds__(256) gemm_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* left = ((void*)((char*)buf_dyn_shmem + 0));
  void* right = ((void*)((char*)buf_dyn_shmem + 8192));
  float acc[64];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int bk = 0; bk < 32; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      *(uint4*)(((half_t*)left) + ((((i_1 * 2048) + ((((int)threadIdx.x) >> 2) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(A), (((((((int)blockIdx.y) * 131072) + (i_1 * 65536)) + ((((int)threadIdx.x) >> 2) * 1024)) + (bk * 32)) + ((((int)threadIdx.x) & 3) * 8)), true, 1048576).get());
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      *(uint4*)(((half_t*)right) + ((((((((((int)threadIdx.x) & 15) >> 3) * 2048) + (i_2 * 1024)) + ((((int)threadIdx.x) >> 4) * 64)) + (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(B), (((((bk * 32768) + (i_2 * 16384)) + ((((int)threadIdx.x) >> 4) * 1024)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 15) * 8)), true, 1048576).get());
    }
    {
      half_t A_local[16];
      half_t B_local[16];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_3 = 0; i_3 < 4; ++i_3) {
          *(uint2*)(A_local + (i_3 * 4)) = *(uint2*)(((half_t*)left) + ((((((((((int)threadIdx.x) & 127) >> 6) * 2048) + (i_3 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 7) >> 2) + ki) & 1) * 16)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 8)) + (((((int)threadIdx.x) & 31) >> 4) * 4)));
        }
        for (int j = 0; j < 4; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = ((half_t*)right)[(((((((((((int)threadIdx.x) >> 7) * 2048) + (ki * 1024)) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id * 64)) + (((((((int)threadIdx.x) & 31) >> 4) + (j >> 1)) & 1) * 32)) + ((((local_id >> 1) + (j & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (local_id & 1)) & 1) * 8)) + (((int)threadIdx.x) & 7))];
          }
        }
        for (int i_4 = 0; i_4 < 4; ++i_4) {
          for (int j_1 = 0; j_1 < 4; ++j_1) {
            *(((float32x4*)acc) + ((i_4 * 4) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local) + i_4), *(((float16x4*)B_local) + j_1), *(((float32x4*)acc) + ((i_4 * 4) + j_1)));
          }
        }
      }
    }
  }
  #pragma unroll
  for (int i_5 = 0; i_5 < 64; ++i_5) {
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_5])), reinterpret_cast<half_t*>(C), ((((((((((int)blockIdx.y) * 131072) + (((((int)threadIdx.x) & 127) >> 6) * 65536)) + ((i_5 >> 4) * 16384)) + ((((int)threadIdx.x) & 15) * 1024)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + ((i_5 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 1048576);
  }
}

