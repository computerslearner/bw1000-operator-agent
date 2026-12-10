#include <hip/hip_runtime.h>
#include <cstdint>
__global__ void empty_probe() { asm volatile(""); }
__global__ void copy_scalar(const float* x,float* y,uint64_t n) {
  uint64_t i=blockIdx.x*uint64_t(blockDim.x)+threadIdx.x;
  if(i<n)y[i]=x[i];
}
__global__ void copy_vector(const float4* x,float4* y,uint64_t n) {
  uint64_t i=blockIdx.x*uint64_t(blockDim.x)+threadIdx.x;
  if(i<n)y[i]=x[i];
}
extern "C" int launch_empty(void* stream) {
  hipLaunchKernelGGL(empty_probe,dim3(1),dim3(64),0,(hipStream_t)stream);
  return int(hipGetLastError());
}
extern "C" int launch_copy(void* x,void* y,uint64_t bytes,int vector,void* stream) {
  uint64_t n=bytes/(vector?16:4);
  if(vector) hipLaunchKernelGGL(copy_vector,dim3((n+255)/256),dim3(256),0,(hipStream_t)stream,(const float4*)x,(float4*)y,n);
  else hipLaunchKernelGGL(copy_scalar,dim3((n+255)/256),dim3(256),0,(hipStream_t)stream,(const float*)x,(float*)y,n);
  return int(hipGetLastError());
}
