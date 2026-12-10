"""Controlled OP02 trial: ordinary scalar loads at block=256, threads=128."""
import torch
import tilelang
import tilelang.language as T

PLAIN_SCALAR_SOURCE = r"""
#include <hip/hip_runtime.h>
__device__ __forceinline__ float hlk_plain_load_scalar(
    const float* base, int offset) {
  return base[offset];
}
"""


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if (block, threads) != (256, 128):
        raise ValueError("this controlled trial requires block=256 and threads=128")

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(PLAIN_SCALAR_SOURCE)
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n, block)):
                for lane in T.Parallel(block):
                    column = tile * block + lane
                    if column < n:
                        partial[lane] += T.call_extern(
                            "float32", "hlk_plain_load_scalar", X.data,
                            row * n + column)
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
