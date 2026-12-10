#include <hip/hip_runtime.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>

static constexpr int COLS = 16384;

// V0: Exact parent-R07 (64 rounds, hcu_buffer_load<float,2>, 2 accumulators)
extern "C" __global__ void __launch_bounds__(128) v0_parent_buf_x2_acc2_r64(const float* __restrict__ X, float* __restrict__ Y) {
  float partial[2];
  extern __shared__ __align__(1024) float workspace[];
  *(float2*)(partial + 0) = make_float2(0.0f, 0.0f);
  for (int tile = 0; tile < 64; ++tile) {
    float2 v_ = *(float2*)(partial + 0);
    float2 v__1 = *(float2*)&(tl::hcu_buffer_load<float, 2, false>(X, ((((int)blockIdx.x) * COLS) + (tile * 256)) + (((int)threadIdx.x) * 2), true, 65536).get());
    float2 out;
    out.x = v_.x + v__1.x;
    out.y = v_.y + v__1.y;
    *(float2*)(partial + 0) = out;
  }
  float total = partial[0] + partial[1];
  total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(total, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V1: Factor D isolated (64 rounds, hcu_buffer_load<float,2>, 1 single accumulator chain)
extern "C" __global__ void __launch_bounds__(128) v1_buf_x2_acc1_r64(const float* __restrict__ X, float* __restrict__ Y) {
  float acc = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  for (int tile = 0; tile < 64; ++tile) {
    float2 v__1 = *(float2*)&(tl::hcu_buffer_load<float, 2, false>(X, ((((int)blockIdx.x) * COLS) + (tile * 256)) + (((int)threadIdx.x) * 2), true, 65536).get());
    acc = (acc + v__1.x) + v__1.y;
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(acc, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V2: Factor B1 isolated (64 rounds, 2x scalar hcu_buffer_load<float,1>, 2 accumulators)
extern "C" __global__ void __launch_bounds__(128) v2_buf_x1_acc2_r64(const float* __restrict__ X, float* __restrict__ Y) {
  float acc0 = 0.0f, acc1 = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  int row_base = ((int)blockIdx.x) * COLS;
  int tid = (int)threadIdx.x;
  for (int tile = 0; tile < 64; ++tile) {
    float a = *(float*)&(tl::hcu_buffer_load<float, 1, false>(X, row_base + tile * 256 + tid, true, 65536).get());
    float b = *(float*)&(tl::hcu_buffer_load<float, 1, false>(X, row_base + tile * 256 + 128 + tid, true, 65536).get());
    acc0 += a;
    acc1 += b;
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(acc0 + acc1, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V3: Factor B2 isolated (64 rounds, 2x plain scalar pointer X[...], 2 accumulators)
extern "C" __global__ void __launch_bounds__(128) v3_ptr_x1_acc2_r64(const float* __restrict__ X, float* __restrict__ Y) {
  float acc0 = 0.0f, acc1 = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  int row_base = ((int)blockIdx.x) * COLS;
  int tid = (int)threadIdx.x;
  for (int tile = 0; tile < 64; ++tile) {
    acc0 += X[row_base + tile * 256 + tid];
    acc1 += X[row_base + tile * 256 + 128 + tid];
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(acc0 + acc1, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V4: Factor C + B2 bridge (128 rounds, 1x scalar hcu_buffer_load<float,1>, 1 accumulator)
extern "C" __global__ void __launch_bounds__(128) v4_buf_x1_acc1_r128(const float* __restrict__ X, float* __restrict__ Y) {
  float acc = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  int row_base = ((int)blockIdx.x) * COLS;
  int tid = (int)threadIdx.x;
  for (int tile = 0; tile < 128; ++tile) {
    float a = *(float*)&(tl::hcu_buffer_load<float, 1, false>(X, row_base + tile * 128 + tid, true, 65536).get());
    acc += a;
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(acc, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V5: Exact child-R07 (128 rounds, 1x plain scalar pointer X[...], 1 accumulator)
extern "C" __global__ void __launch_bounds__(128) v5_child_ptr_x1_acc1_r128(const float* __restrict__ X, float* __restrict__ Y) {
  float partial = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  for (int tile = 0; tile < 128; ++tile) {
    partial = partial + X[((((int)blockIdx.x) * COLS) + (tile * 128)) + ((int)threadIdx.x)];
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(partial, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

// V6: Plain pointer float2 vector load (64 rounds, const float2* X, 2 accumulators)
extern "C" __global__ void __launch_bounds__(128) v6_ptr_x2_acc2_r64(const float* __restrict__ X, float* __restrict__ Y) {
  float acc0 = 0.0f, acc1 = 0.0f;
  extern __shared__ __align__(1024) float workspace[];
  const float2* X2 = reinterpret_cast<const float2*>(X);
  int row_base2 = ((int)blockIdx.x) * (COLS / 2);
  int tid = (int)threadIdx.x;
  for (int tile = 0; tile < 64; ++tile) {
    float2 v = X2[row_base2 + tile * 128 + tid];
    acc0 += v.x;
    acc1 += v.y;
  }
  float total = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(acc0 + acc1, workspace);
  tl::hcu_buffer_store<float, 1, false>(tl::bit_cast<tl::thread_buffer<float, 1>>(total), Y, (int)blockIdx.x, true, 4);
}

extern "C" int launch_variant(int vid, const float* X, float* Y, hipStream_t stream) {
  dim3 grid(4, 1, 1);
  dim3 block(128, 1, 1);
  size_t smem = 512;
  switch (vid) {
    case 0: hipLaunchKernelGGL(v0_parent_buf_x2_acc2_r64, grid, block, smem, stream, X, Y); break;
    case 1: hipLaunchKernelGGL(v1_buf_x2_acc1_r64, grid, block, smem, stream, X, Y); break;
    case 2: hipLaunchKernelGGL(v2_buf_x1_acc2_r64, grid, block, smem, stream, X, Y); break;
    case 3: hipLaunchKernelGGL(v3_ptr_x1_acc2_r64, grid, block, smem, stream, X, Y); break;
    case 4: hipLaunchKernelGGL(v4_buf_x1_acc1_r128, grid, block, smem, stream, X, Y); break;
    case 5: hipLaunchKernelGGL(v5_child_ptr_x1_acc1_r128, grid, block, smem, stream, X, Y); break;
    case 6: hipLaunchKernelGGL(v6_ptr_x2_acc2_r64, grid, block, smem, stream, X, Y); break;
    default: return -1;
  }
  return (int)hipGetLastError();
}
