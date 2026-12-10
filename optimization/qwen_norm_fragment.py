"""Two independent substitutions within the BF16 Qwen2 post-attention RMSNorm."""
import ctypes as C
import torch


class QwenNormFragment:
    def __init__(self, library):
        self.library=C.CDLL(str(library))
        self.inv=self.library.inv_launch
        self.inv.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_float,C.c_void_p]
        self.apply=self.library.apply_launch
        self.apply.argtypes=[C.c_void_p]*4+[C.c_int,C.c_int,C.c_void_p]

    def __call__(self,x,gamma,eps,path):
        if path not in ('original','stats','scale','both'):
            raise ValueError('unknown normalization path')
        if (x.dtype!=torch.bfloat16 or gamma.dtype!=x.dtype or x.device!=gamma.device
                or x.device.type!='cuda' or x.device.index!=torch.cuda.current_device()
                or not x.is_contiguous() or not gamma.is_contiguous()
                or x.ndim<1 or list(gamma.shape)!=[x.size(-1)] or not 0<x.numel()<2**31-256):
            raise ValueError('expected contiguous colocated BF16 activations and a width-matched weight')
        n=x.size(-1)
        m=x.numel()//n
        xf=None
        if path in ('stats','both'):
            inv=torch.empty((*x.shape[:-1],1),device=x.device,dtype=torch.float32)
            stream=torch.cuda.current_stream(x.device).cuda_stream
            rc=self.inv(x.data_ptr(),inv.data_ptr(),m,n,eps,stream)
            if rc: raise RuntimeError(f'HIP inverse RMS error {rc}')
        else:
            xf=x.float()
            inv=torch.rsqrt(xf.pow(2).mean(-1,keepdim=True)+eps)
        if path in ('scale','both'):
            y=torch.empty_like(x)
            stream=torch.cuda.current_stream(x.device).cuda_stream
            rc=self.apply(x.data_ptr(),gamma.data_ptr(),inv.data_ptr(),y.data_ptr(),m,n,stream)
            if rc: raise RuntimeError(f'HIP normalization error {rc}')
            return y
        if xf is None:xf=x.float()
        return gamma*(xf*inv).to(x.dtype)
