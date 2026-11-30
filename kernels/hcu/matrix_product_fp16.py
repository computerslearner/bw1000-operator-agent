"""Diagnostic derivative: identical mapped TileLang GEMM, FP32 product exposed."""
import torch
import tilelang
import tilelang.language as T


def parent(a,b,bias):
    product=torch.mm(a.float(),b.float()).half()
    return torch.nn.functional.silu((product+bias).float()).half()


def build(m,n,k,*,block=256,threads=256):
    block_m=64
    block_n=64
    block_k=32
    num_warps=8
    num_stages=2

    @T.prim_func
    def gemm_silu(A:T.Tensor((m,k),"float16"),B:T.Tensor((k,n),"float16"),
                  Output:T.Tensor((m,n),"float32")):
        with T.Kernel(T.ceildiv(n,block_n),T.ceildiv(m,block_m),threads=threads) as (bx,by):
            T.import_source("#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n")
            acc=T.alloc_fragment((block_m,block_n),"float32")
            T.clear(acc)
            for ko in T.serial(T.ceildiv(k,block_k)):
                a_frag=T.alloc_fragment((block_m,block_k),"float16")
                b_frag=T.alloc_fragment((block_k,block_n),"float16")
                T.copy(A[by*block_m:(by+1)*block_m,ko*block_k:(ko+1)*block_k],a_frag)
                T.copy(B[ko*block_k:(ko+1)*block_k,bx*block_n:(bx+1)*block_n],b_frag)
                T.gemm(a_frag,b_frag,acc)
            for i,j in T.Parallel(block_m,block_n):
                row=by*block_m+i
                col=bx*block_n+j
                if row<m and col<n:
                    Output[row,col]=acc[i,j]

    architecture=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    kernel=tilelang.compile(gemm_silu,target={"kind":"hcu","mcpu":architecture})

    def call(a,b,output):
        kernel(a,b,output)
    def return_tensor(a,b):
        output=torch.empty((m,n),dtype=torch.float32,device=a.device)
        kernel(a,b,output)
        return output
    call.return_tensor=return_tensor
    return call
