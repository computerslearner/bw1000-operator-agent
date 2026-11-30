"""Controlled FP32 library GEMM plus one contract-preserving FP16 epilogue."""
import torch
import tilelang
import tilelang.language as T


def library_product(a,b):
    # Both research arms use this exact eager FP32 GEMM and include both input conversions.
    return torch.mm(a.float(),b.float())


def parent(a,b,bias):
    product=library_product(a,b).half()
    return torch.nn.functional.silu((product+bias).float()).half()


STRATEGY = "early"

def build(m,n,k,*,block=256,threads=128):
    strategy=STRATEGY
    @T.prim_func
    def epilogue(Product:T.Tensor((m,n),"float32"),Bias:T.Tensor((n,),"float16"),
                 Output:T.Tensor((m,n),"float16")):
        with T.Kernel(T.ceildiv(m*n,block),threads=threads) as tile:
            for lane in T.Parallel(block):
                index=tile*block+lane
                if index<m*n:
                    row,col=index//n,index%n
                    c=T.Cast("float16",Product[row,col])
                    d=T.Cast("float16",T.Cast("float32",c)+T.Cast("float32",Bias[col]))
                    value=T.Cast("float32",d)
                    Output[row,col]=T.Cast("float16",value/(T.float32(1)+T.exp(-value)))
    architecture=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    finish=tilelang.compile(epilogue,target={"kind":"hcu","mcpu":architecture})
    def call(a,b,bias,output):
        product=library_product(a,b)
        finish(product,bias,output)
    def return_tensor(a,b,bias):
        # Upper-layer engineering call: conversion temporaries have left scope before output allocation.
        product=library_product(a,b)
        output=torch.empty((m,n),dtype=torch.float16,device=a.device)
        finish(product,bias,output)
        return output
    call.return_tensor=return_tensor
    call.parent=parent
    call.get_kernel_source=finish.get_kernel_source
    return call
