#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using f4 = float __attribute__((ext_vector_type(4)));
#ifndef PROBE_MODE
#define PROBE_MODE 1
#endif
extern "C" __global__ void matrix_probe(const h4* a,const h4* b,const f4* initial,f4* out,int loops) {
 unsigned lane=threadIdx.x;
 f4 accum=initial[lane];
 for(int i=0;i<loops;++i) {
#if PROBE_MODE == 0
  accum=__builtin_hcu_mmac_f32_16x16x16_f16(a[lane],b[lane],accum);
#elif PROBE_MODE == 1
  accum=__builtin_amdgcn_mmac_f32_16x16x16f16(a[lane],b[lane],accum);
#else
  accum=__builtin_amdgcn_mfma_f32_16x16x16f16(a[lane],b[lane],accum,0,0,0);
#endif
 }
 out[lane]=accum;
}
extern "C" int launch_probe(const void* a,const void* b,const void* c,void* out,int loops,hipStream_t stream) {
 hipLaunchKernelGGL(matrix_probe,dim3(1),dim3(64),0,stream,(const h4*)a,(const h4*)b,(const f4*)c,(f4*)out,loops);
 return int(hipGetLastError());
}
extern "C" int create_gemm(void** handle) {return int(rocblas_create_handle((rocblas_handle*)handle));}
extern "C" int destroy_gemm(void* handle) {return int(rocblas_destroy_handle((rocblas_handle)handle));}
extern "C" int mixed_gemm(void* handle,const void* a,const void* b,void* c,int m,int n,int k,hipStream_t stream,unsigned flags) {
 auto h=(rocblas_handle)handle;
 auto status=rocblas_set_stream(h,stream);if(status)return int(status);
 float alpha=1,beta=0;
 return int(rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,n,m,k,&alpha,
  b,rocblas_datatype_f16_r,n,a,rocblas_datatype_f16_r,k,&beta,
  c,rocblas_datatype_f32_r,n,c,rocblas_datatype_f32_r,n,rocblas_datatype_f32_r,
  rocblas_gemm_algo_standard,0,flags));
}
