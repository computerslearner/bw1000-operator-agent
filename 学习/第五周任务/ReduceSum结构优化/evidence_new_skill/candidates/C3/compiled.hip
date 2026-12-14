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

extern "C" __global__ void __launch_bounds__(128) main_kernel(float* __restrict__ X, float* __restrict__ Y) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_2 = ((void*)((char*)buf_dyn_shmem + 0));
  float pa[2];
  float pb[2];
  float total[1];
  float rest[1];
  float tail[2];
  float tail_total[1];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(pa + 0) = make_float2(broadcast_var, broadcast_var);
  float broadcast_var_1 = 0.000000e+00f;
  *(float2*)(pb + 0) = make_float2(broadcast_var_1, broadcast_var_1);
  for (int tile = 0; tile < 8; ++tile) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      pa[i] = (pa[i] + X[(((tile * 512) + (i * 256)) + (((int)threadIdx.x) * 2))]);
      pb[i] = (pb[i] + X[((((tile * 512) + (i * 256)) + (((int)threadIdx.x) * 2)) + 1)]);
    }
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + pa[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(((float*)workspace_2)[0])));
  rest[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
    rest[0] = (rest[0] + pb[rv_1]);
  }
  __syncthreads();
  rest[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(rest[0], (&(((float*)workspace_1)[0])));
  total[0] = (total[0] + rest[0]);
  float broadcast_var_2 = 0.000000e+00f;
  *(float2*)(tail + 0) = make_float2(broadcast_var_2, broadcast_var_2);
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if (((i_1 * 128) + ((int)threadIdx.x)) < 1) {
      tail[i_1] = X[(((i_1 * 128) + ((int)threadIdx.x)) + 4096)];
    }
  }
  tail_total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_2 = 0; rv_2 < 2; ++rv_2) {
    tail_total[0] = (tail_total[0] + tail[rv_2]);
  }
  __syncthreads();
  tail_total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(tail_total[0], (&(((float*)workspace)[0])));
  total[0] = (total[0] + tail_total[0]);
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

extern "C" __global__ void __launch_bounds__(128) main_kernel(float* __restrict__ X, float* __restrict__ Y) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_2 = ((void*)((char*)buf_dyn_shmem + 0));
  float pa[2];
  float pb[2];
  float total[1];
  float rest[1];
  float tail[2];
  float tail_total[1];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(pa + 0) = make_float2(broadcast_var, broadcast_var);
  float broadcast_var_1 = 0.000000e+00f;
  *(float2*)(pb + 0) = make_float2(broadcast_var_1, broadcast_var_1);
  for (int tile = 0; tile < 8; ++tile) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      pa[i] = (pa[i] + X[((((((int)blockIdx.x) * 4097) + (tile * 512)) + (i * 256)) + (((int)threadIdx.x) * 2))]);
      pb[i] = (pb[i] + X[(((((((int)blockIdx.x) * 4097) + (tile * 512)) + (i * 256)) + (((int)threadIdx.x) * 2)) + 1)]);
    }
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + pa[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(((float*)workspace_2)[0])));
  rest[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
    rest[0] = (rest[0] + pb[rv_1]);
  }
  __syncthreads();
  rest[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(rest[0], (&(((float*)workspace_1)[0])));
  total[0] = (total[0] + rest[0]);
  float broadcast_var_2 = 0.000000e+00f;
  *(float2*)(tail + 0) = make_float2(broadcast_var_2, broadcast_var_2);
  #pragma unroll
  for (int i_1 = 0; i_1 < 2; ++i_1) {
    if (((i_1 * 128) + ((int)threadIdx.x)) < 1) {
      tail[i_1] = X[((((((int)blockIdx.x) * 4097) + (i_1 * 128)) + ((int)threadIdx.x)) + 4096)];
    }
  }
  tail_total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_2 = 0; rv_2 < 2; ++rv_2) {
    tail_total[0] = (tail_total[0] + tail[rv_2]);
  }
  __syncthreads();
  tail_total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(tail_total[0], (&(((float*)workspace)[0])));
  total[0] = (total[0] + tail_total[0]);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total[0]), reinterpret_cast<float*>(Y), ((int)blockIdx.x), true, 128);
}


### R07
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
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  float pa[2];
  float pb[2];
  float total[1];
  float rest[1];
  float broadcast_var = 0.000000e+00f;
  *(float2*)(pa + 0) = make_float2(broadcast_var, broadcast_var);
  float broadcast_var_1 = 0.000000e+00f;
  *(float2*)(pb + 0) = make_float2(broadcast_var_1, broadcast_var_1);
  for (int tile = 0; tile < 32; ++tile) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      pa[i] = (pa[i] + X[((((((int)blockIdx.x) * 16384) + (tile * 512)) + (i * 256)) + (((int)threadIdx.x) * 2))]);
      pb[i] = (pb[i] + X[(((((((int)blockIdx.x) * 16384) + (tile * 512)) + (i * 256)) + (((int)threadIdx.x) * 2)) + 1)]);
    }
  }
  total[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    total[0] = (total[0] + pa[rv]);
  }
  total[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total[0], (&(((float*)workspace_1)[0])));
  rest[0] = 0.000000e+00f;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
    rest[0] = (rest[0] + pb[rv_1]);
  }
  __syncthreads();
  rest[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(rest[0], (&(((float*)workspace)[0])));
  total[0] = (total[0] + rest[0]);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total[0]), reinterpret_cast<float*>(Y), ((int)blockIdx.x), true, 4);
}

