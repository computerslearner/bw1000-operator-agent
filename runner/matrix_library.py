"""Trusted dynamic FP16-input/FP32-output rocBLAS bridge, independently capability-probed."""
import ctypes as C
import hashlib,json,time
from pathlib import Path
import torch
_ROOT=Path(__file__).resolve().parents[1]
_LIBRARY=_ROOT/'runtime/matrix04/mixed_gemm.so'
_HANDLE=None
_LIB=None

def fp16_fp32(a,b):
 global _HANDLE,_LIB
 if a.dtype!=torch.float16 or b.dtype!=torch.float16 or not a.is_cuda or not b.is_cuda or a.device!=b.device or a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0] or not a.is_contiguous() or not b.is_contiguous():raise ValueError('expected contiguous same-device dynamic FP16 A[M,K],B[K,N]')
 if _LIB is None:
  started=time.perf_counter();_LIB=C.CDLL(str(_LIBRARY));_HANDLE=C.c_void_p()
  if _LIB.create_gemm(C.byref(_HANDLE)):raise RuntimeError('rocblas_create_handle failed')
  _LIB.mixed_gemm.argtypes=[C.c_void_p]*4+[C.c_int]*3+[C.c_void_p,C.c_uint]
  print('MATRIX04_LIBRARY_INIT='+json.dumps({'seconds':time.perf_counter()-started,'library_sha256':hashlib.sha256(_LIBRARY.read_bytes()).hexdigest(),'cached_state':'rocblas handle only; no weight cache'}),flush=True)
 m,k=a.shape;n=b.shape[1];out=torch.empty((m,n),dtype=torch.float32,device=a.device)
 code=_LIB.mixed_gemm(_HANDLE,a.data_ptr(),b.data_ptr(),out.data_ptr(),m,n,k,torch.cuda.current_stream().cuda_stream,0)
 if code:raise RuntimeError('rocblas_gemm_ex status '+str(code))
 return out
