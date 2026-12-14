### K1040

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

extern "C" __global__ void __launch_bounds__(128) gemm_tail_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* left = ((void*)((char*)buf_dyn_shmem + 0));
  void* right = ((void*)((char*)buf_dyn_shmem + 4096));
  float acc[32];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int bk = 0; bk < 33; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 4; ++i_1) {
      half_t broadcast_var_1 = half_t(0.000000e+00f);
      bool pred = (((bk * 2) + ((((int)threadIdx.x) & 7) >> 2)) < 65);
      *(uint2*)(((half_t*)left) + (((i_1 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, true>(reinterpret_cast<const half_t*>(A), (((((((int)blockIdx.y) * 66560) + (i_1 * 16640)) + ((((int)threadIdx.x) >> 3) * 1040)) + (bk * 32)) + ((((int)threadIdx.x) & 7) * 4)), pred, 1064960).get());
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 4; ++i_2) {
      half_t broadcast_var_2 = half_t(0.000000e+00f);
      bool pred_1 = (((bk * 2) + (i_2 >> 1)) < 65);
      *(uint2*)(((half_t*)right) + (((i_2 * 512) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_2 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, true>(reinterpret_cast<const half_t*>(B), (((((bk * 32768) + (i_2 * 8192)) + ((((int)threadIdx.x) >> 4) * 1024)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)), pred_1, 1064960).get());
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


### K270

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

extern "C" __global__ void __launch_bounds__(128) gemm_tail_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* left = ((void*)((char*)buf_dyn_shmem + 0));
  void* right = ((void*)((char*)buf_dyn_shmem + 4096));
  float acc[32];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int bk = 0; bk < 9; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      half_t broadcast_var_1 = half_t(0.000000e+00f);
      bool pred = (((bk * 16) + (((int)threadIdx.x) & 15)) < 135);
      *(uint1*)(((half_t*)left) + ((((i_1 * 256) + ((((int)threadIdx.x) >> 4) * 32)) + ((((((int)threadIdx.x) & 15) >> 1) ^ (((i_1 & 1) * 4) + (((int)threadIdx.x) >> 5))) * 4)) + ((((int)threadIdx.x) & 1) * 2))) = *(uint1*)&(tl::hcu_buffer_load<half_t, 2, true>(reinterpret_cast<const half_t*>(A), (((((((int)blockIdx.y) * 17280) + (i_1 * 2160)) + ((((int)threadIdx.x) >> 4) * 270)) + (bk * 32)) + ((((int)threadIdx.x) & 15) * 2)), pred, 69120).get());
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 4; ++i_2) {
      half_t broadcast_var_2 = half_t(0.000000e+00f);
      bool pred_1 = ((((bk * 16) + (i_2 * 4)) + (((int)threadIdx.x) >> 5)) < 135);
      *(uint2*)(((half_t*)right) + (((i_2 * 512) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_2 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, true>(reinterpret_cast<const half_t*>(B), (((((bk * 8192) + (i_2 * 2048)) + ((((int)threadIdx.x) >> 4) * 256)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)), pred_1, 69120).get());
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
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_5])), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 16384) + ((((int)threadIdx.x) >> 6) * 8192)) + ((i_5 >> 4) * 4096)) + ((((int)threadIdx.x) & 15) * 256)) + (((int)blockIdx.x) * 64)) + ((i_5 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 65536);
  }
}


### K530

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

extern "C" __global__ void __launch_bounds__(128) gemm_tail_kernel(half_t* __restrict__ A, half_t* __restrict__ B, half_t* __restrict__ C) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* left = ((void*)((char*)buf_dyn_shmem + 0));
  void* right = ((void*)((char*)buf_dyn_shmem + 4096));
  float acc[32];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  for (int bk = 0; bk < 17; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; ++i_1) {
      half_t broadcast_var_1 = half_t(0.000000e+00f);
      bool pred = (((bk * 16) + (((int)threadIdx.x) & 15)) < 265);
      *(uint1*)(((half_t*)left) + ((((i_1 * 256) + ((((int)threadIdx.x) >> 4) * 32)) + ((((((int)threadIdx.x) & 15) >> 1) ^ (((i_1 & 1) * 4) + (((int)threadIdx.x) >> 5))) * 4)) + ((((int)threadIdx.x) & 1) * 2))) = *(uint1*)&(tl::hcu_buffer_load<half_t, 2, true>(reinterpret_cast<const half_t*>(A), (((((((int)blockIdx.y) * 33920) + (i_1 * 4240)) + ((((int)threadIdx.x) >> 4) * 530)) + (bk * 32)) + ((((int)threadIdx.x) & 15) * 2)), pred, 271360).get());
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 4; ++i_2) {
      half_t broadcast_var_2 = half_t(0.000000e+00f);
      bool pred_1 = ((((bk * 16) + (i_2 * 4)) + (((int)threadIdx.x) >> 5)) < 265);
      *(uint2*)(((half_t*)right) + (((i_2 * 512) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_2 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, true>(reinterpret_cast<const half_t*>(B), (((((bk * 16384) + (i_2 * 4096)) + ((((int)threadIdx.x) >> 4) * 512)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)), pred_1, 271360).get());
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
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_5])), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 32768) + ((((int)threadIdx.x) >> 6) * 16384)) + ((i_5 >> 4) * 8192)) + ((((int)threadIdx.x) & 15) * 512)) + (((int)blockIdx.x) * 64)) + ((i_5 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 262144);
  }
}


### M1024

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
  void* right = ((void*)((char*)buf_dyn_shmem + 8192));
  float acc[32];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    *(uint2*)(((half_t*)left) + (((i_1 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((int)blockIdx.y) * 65536) + (i_1 * 16384)) + ((((int)threadIdx.x) >> 3) * 1024)) + ((((int)threadIdx.x) & 7) * 4)), true, 1048576).get());
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    *(uint2*)(((half_t*)right) + (((i_2 * 512) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_2 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((i_2 * 8192) + ((((int)threadIdx.x) >> 4) * 1024)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)), true, 1048576).get());
  }
  for (int bk = 0; bk < 31; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_3 = 0; i_3 < 4; ++i_3) {
      *(uint2*)(((half_t*)left) + ((((((bk + 1) & 1) * 2048) + (i_3 * 512)) + ((((int)threadIdx.x) >> 3) * 32)) + (((((int)threadIdx.x) & 7) ^ (((int)threadIdx.x) >> 4)) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(A), ((((((((int)blockIdx.y) * 65536) + (i_3 * 16384)) + ((((int)threadIdx.x) >> 3) * 1024)) + (bk * 32)) + ((((int)threadIdx.x) & 7) * 4)) + 32), true, 1048576).get());
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) {
      *(uint2*)(((half_t*)right) + ((((((bk + 1) & 1) * 2048) + (i_4 * 512)) + ((((int)threadIdx.x) >> 4) * 64)) + (((((int)threadIdx.x) & 15) ^ (((i_4 & 1) * 8) + (((int)threadIdx.x) >> 4))) * 4))) = *(uint2*)&(tl::hcu_buffer_load<half_t, 4, false>(reinterpret_cast<const half_t*>(B), ((((((bk * 32768) + (i_4 * 8192)) + ((((int)threadIdx.x) >> 4) * 1024)) + (((int)blockIdx.x) * 64)) + ((((int)threadIdx.x) & 15) * 4)) + 32768), true, 1048576).get());
    }
    {
      half_t A_local[8];
      half_t B_local[16];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_5 = 0; i_5 < 2; ++i_5) {
          *(uint2*)(A_local + (i_5 * 4)) = *(uint2*)(((half_t*)left) + ((((((bk & 1) * 2048) + ((((int)threadIdx.x) >> 6) * 1024)) + (i_5 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)));
        }
        for (int j = 0; j < 4; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = ((half_t*)right)[(((((((bk & 1) * 2048) + (ki * 1024)) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id * 64)) + ((((j * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id)) * 4)) + (((int)threadIdx.x) & 3))];
          }
        }
        for (int i_6 = 0; i_6 < 2; ++i_6) {
          for (int j_1 = 0; j_1 < 4; ++j_1) {
            *(((float32x4*)acc) + ((i_6 * 4) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local) + i_6), *(((float16x4*)B_local) + j_1), *(((float32x4*)acc) + ((i_6 * 4) + j_1)));
          }
        }
      }
    }
  }
  {
    half_t A_local_1[8];
    half_t B_local_1[16];
    for (int ki_1 = 0; ki_1 < 2; ++ki_1) {
      for (int i_7 = 0; i_7 < 2; ++i_7) {
        *(uint2*)(A_local_1 + (i_7 * 4)) = *(uint2*)(((half_t*)left) + ((((((((int)threadIdx.x) >> 6) * 1024) + (i_7 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + ((((ki_1 * 4) + ((((int)threadIdx.x) & 63) >> 4)) ^ ((((int)threadIdx.x) & 15) >> 1)) * 4)) + 2048));
      }
      for (int j_2 = 0; j_2 < 4; ++j_2) {
        for (int local_id_1 = 0; local_id_1 < 4; ++local_id_1) {
          B_local_1[((j_2 * 4) + local_id_1)] = ((half_t*)right)[((((((ki_1 * 1024) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id_1 * 64)) + ((((j_2 * 4) + ((((int)threadIdx.x) & 15) >> 2)) ^ ((((((int)threadIdx.x) & 63) >> 4) * 4) + local_id_1)) * 4)) + (((int)threadIdx.x) & 3)) + 2048)];
        }
      }
      for (int i_8 = 0; i_8 < 2; ++i_8) {
        for (int j_3 = 0; j_3 < 4; ++j_3) {
          *(((float32x4*)acc) + ((i_8 * 4) + j_3)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local_1) + i_8), *(((float16x4*)B_local_1) + j_3), *(((float32x4*)acc) + ((i_8 * 4) + j_3)));
        }
      }
    }
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 32; ++i_9) {
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_9])), reinterpret_cast<half_t*>(C), (((((((((int)blockIdx.y) * 65536) + ((((int)threadIdx.x) >> 6) * 32768)) + ((i_9 >> 4) * 16384)) + ((((int)threadIdx.x) & 15) * 1024)) + (((int)blockIdx.x) * 64)) + ((i_9 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 1048576);
  }
}


### M2048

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
  void* right = ((void*)((char*)buf_dyn_shmem + 16384));
  float acc[64];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float broadcast_var = 0.000000e+00f;
    *(float4*)(acc + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    *(uint4*)(((half_t*)left) + ((((i_1 * 2048) + ((((int)threadIdx.x) >> 2) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(A), ((((((int)blockIdx.y) * 262144) + (i_1 * 131072)) + ((((int)threadIdx.x) >> 2) * 2048)) + ((((int)threadIdx.x) & 3) * 8)), true, 4194304).get());
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    *(uint4*)(((half_t*)right) + ((((((((((int)threadIdx.x) & 15) >> 3) * 2048) + (i_2 * 1024)) + ((((int)threadIdx.x) >> 4) * 64)) + (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(B), ((((i_2 * 32768) + ((((int)threadIdx.x) >> 4) * 2048)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 15) * 8)), true, 4194304).get());
  }
  for (int bk = 0; bk < 63; ++bk) {
    __syncthreads();
    #pragma unroll
    for (int i_3 = 0; i_3 < 2; ++i_3) {
      *(uint4*)(((half_t*)left) + (((((((bk + 1) & 1) * 4096) + (i_3 * 2048)) + ((((int)threadIdx.x) >> 2) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(A), ((((((((int)blockIdx.y) * 262144) + (i_3 * 131072)) + ((((int)threadIdx.x) >> 2) * 2048)) + (bk * 32)) + ((((int)threadIdx.x) & 3) * 8)) + 32), true, 4194304).get());
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 2; ++i_4) {
      *(uint4*)(((half_t*)right) + (((((((((bk + 1) & 1) * 4096) + (((((int)threadIdx.x) & 15) >> 3) * 2048)) + (i_4 * 1024)) + ((((int)threadIdx.x) >> 4) * 64)) + (((((((int)threadIdx.x) & 127) >> 6) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8))) = *(uint4*)&(tl::hcu_buffer_load<half_t, 8, false>(reinterpret_cast<const half_t*>(B), ((((((bk * 65536) + (i_4 * 32768)) + ((((int)threadIdx.x) >> 4) * 2048)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) & 15) * 8)) + 65536), true, 4194304).get());
    }
    {
      half_t A_local[16];
      half_t B_local[16];
      __syncthreads();
      for (int ki = 0; ki < 2; ++ki) {
        for (int i_5 = 0; i_5 < 4; ++i_5) {
          *(uint2*)(A_local + (i_5 * 4)) = *(uint2*)(((half_t*)left) + ((((((((bk & 1) * 4096) + (((((int)threadIdx.x) & 127) >> 6) * 2048)) + (i_5 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 7) >> 2) + ki) & 1) * 16)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 8)) + (((((int)threadIdx.x) & 31) >> 4) * 4)));
        }
        for (int j = 0; j < 4; ++j) {
          for (int local_id = 0; local_id < 4; ++local_id) {
            B_local[((j * 4) + local_id)] = ((half_t*)right)[((((((((((bk & 1) * 4096) + ((((int)threadIdx.x) >> 7) * 2048)) + (ki * 1024)) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id * 64)) + (((((((int)threadIdx.x) & 31) >> 4) + (j >> 1)) & 1) * 32)) + ((((local_id >> 1) + (j & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (local_id & 1)) & 1) * 8)) + (((int)threadIdx.x) & 7))];
          }
        }
        for (int i_6 = 0; i_6 < 4; ++i_6) {
          for (int j_1 = 0; j_1 < 4; ++j_1) {
            *(((float32x4*)acc) + ((i_6 * 4) + j_1)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local) + i_6), *(((float16x4*)B_local) + j_1), *(((float32x4*)acc) + ((i_6 * 4) + j_1)));
          }
        }
      }
    }
  }
  {
    half_t A_local_1[16];
    half_t B_local_1[16];
    for (int ki_1 = 0; ki_1 < 2; ++ki_1) {
      for (int i_7 = 0; i_7 < 4; ++i_7) {
        *(uint2*)(A_local_1 + (i_7 * 4)) = *(uint2*)(((half_t*)left) + (((((((((((int)threadIdx.x) & 127) >> 6) * 2048) + (i_7 * 512)) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 7) >> 2) + ki_1) & 1) * 16)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 8)) + (((((int)threadIdx.x) & 31) >> 4) * 4)) + 4096));
      }
      for (int j_2 = 0; j_2 < 4; ++j_2) {
        for (int local_id_1 = 0; local_id_1 < 4; ++local_id_1) {
          B_local_1[((j_2 * 4) + local_id_1)] = ((half_t*)right)[((((((((((((int)threadIdx.x) >> 7) * 2048) + (ki_1 * 1024)) + (((((int)threadIdx.x) & 63) >> 4) * 256)) + (local_id_1 * 64)) + (((((((int)threadIdx.x) & 31) >> 4) + (j_2 >> 1)) & 1) * 32)) + ((((local_id_1 >> 1) + (j_2 & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (local_id_1 & 1)) & 1) * 8)) + (((int)threadIdx.x) & 7)) + 4096)];
        }
      }
      for (int i_8 = 0; i_8 < 4; ++i_8) {
        for (int j_3 = 0; j_3 < 4; ++j_3) {
          *(((float32x4*)acc) + ((i_8 * 4) + j_3)) = __builtin_hcu_mmac_f32_16x16x16_f16(*(((float16x4*)A_local_1) + i_8), *(((float16x4*)B_local_1) + j_3), *(((float32x4*)acc) + ((i_8 * 4) + j_3)));
        }
      }
    }
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 64; ++i_9) {
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)acc[i_9])), reinterpret_cast<half_t*>(C), ((((((((((int)blockIdx.y) * 262144) + (((((int)threadIdx.x) & 127) >> 6) * 131072)) + ((i_9 >> 4) * 32768)) + ((((int)threadIdx.x) & 15) * 2048)) + (((int)blockIdx.x) * 128)) + ((((int)threadIdx.x) >> 7) * 64)) + ((i_9 & 15) * 4)) + ((((int)threadIdx.x) & 63) >> 4)), true, 4194304);
  }
}

