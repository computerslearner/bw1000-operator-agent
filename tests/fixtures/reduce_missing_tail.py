"""Controlled missing-last-column fixture; never a ranked candidate."""
from kernels.hcu.reduce_sum_fp32 import build as correct_build


def build(m,n,*,block=256,threads=128):
    if n < 2:
        raise ValueError("this fixture requires at least two columns")
    compiled=correct_build(m,n-1,block=block,threads=threads)
    def call(x,y):
        compiled(x[:,:-1].contiguous(),y)
    call.get_kernel_source=compiled.get_kernel_source
    return call
