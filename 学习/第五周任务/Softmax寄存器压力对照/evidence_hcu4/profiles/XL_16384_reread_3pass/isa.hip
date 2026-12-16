#include <hip/hip_runtime.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/gemm.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>

extern "C" __global__ void __launch_bounds__(256) main_reread_kernel(half_t* __restrict__ X, half_t* __restrict__ Y) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace_1 = ((void*)((char*)buf_dyn_shmem + 0));
  float rmax[1];
  float rsum[1];
  float tbuf[1];
  float tmax[1];
  float tsum[1];
  rmax[0] = -1.000000e+30f;
  rsum[0] = 0.000000e+00f;
  __syncthreads();
  for (int kt = 0; kt < 64; ++kt) {
    tbuf[0] = ((float)X[(((((int)blockIdx.x) * 16384) + (kt * 256)) + ((int)threadIdx.x))]);
    tmax[0] = -HUGE_VALF;
    tmax[0] = max(tmax[0], tbuf[0]);
    tmax[0] = tl::AllReduce<tl::MaxOp, 256, 1, 0>::run(tmax[0], (&(((float*)workspace_1)[0])));
    rmax[0] = max(rmax[0], tmax[0]);
  }
  __syncthreads();
  for (int kt_1 = 0; kt_1 < 64; ++kt_1) {
    tbuf[0] = expf((((float)X[(((((int)blockIdx.x) * 16384) + (kt_1 * 256)) + ((int)threadIdx.x))]) - rmax[0]));
    tsum[0] = 0.000000e+00f;
    tsum[0] = (tsum[0] + tbuf[0]);
    tsum[0] = tl::AllReduce<tl::SumOp, 256, 1, 0>::run(tsum[0], (&(((float*)workspace)[0])));
    rsum[0] = (rsum[0] + tsum[0]);
  }
  for (int kt_2 = 0; kt_2 < 64; ++kt_2) {
    float val = (expf((((float)X[(((((int)blockIdx.x) * 16384) + (kt_2 * 256)) + ((int)threadIdx.x))]) - rmax[0])) / rsum[0]);
    tl::hcu_buffer_store<half_t, 1, false>(tl::bit_cast<tl::thread_buffer<half_t, 1>>(((half_t)val)), reinterpret_cast<half_t*>(Y), (((((int)blockIdx.x) * 16384) + (kt_2 * 256)) + ((int)threadIdx.x)), true, 4194304);
  }
}

