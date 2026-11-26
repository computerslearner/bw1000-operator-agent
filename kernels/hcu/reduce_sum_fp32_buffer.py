"""Controlled OP02 trial: scalar HCU buffer loads at block=threads=256."""
import torch
import tilelang
import tilelang.language as T


BUFFER_SCALAR_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <tl_templates/hcu/copy.h>
__device__ __forceinline__ float hlk_buffer_load_scalar(
    const float* base, int offset, int element_count) {
  return tl::hcu_buffer_load<float, 1, false>(
      base, offset, true, element_count).get(0);
}
"""


def build(m, n, *, block=256, threads=256):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if (block, threads) != (256, 256):
        raise ValueError("this controlled trial requires block=256 and threads=256")

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(BUFFER_SCALAR_SOURCE)
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n, block)):
                for lane in T.Parallel(block):
                    column = tile * block + lane
                    if column < n:
                        partial[lane] += T.call_extern(
                            "float32", "hlk_buffer_load_scalar", X.data,
                            row * n + column, m * n)
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
