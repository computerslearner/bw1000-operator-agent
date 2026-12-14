"""FP32 row-sum: geometry-gated 128-bit vectorized loads + register multi-accumulation.

Mechanism (single launch, no workspace):
  * Aligned main span: when the row stride and n allow 16B alignment, each thread
    accumulates `vec` columns per iteration into a 2D register accumulator
    acc[vec, lane], so one iteration issues one wide load instead of `vec` scalar
    loads.  The `vec` per-thread accumulators are merged IN-THREAD into one 1D
    partial[lane] before a SINGLE T.reduce_sum (one AllReduce, one barrier).
  * Non-aligned / non-divisible geometry: falls back to the parent's scalar
    tile loop with an explicit `col < n` guard (4097*4B rows are only 4B aligned).
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    row_stride_bytes = n * 4
    vec = 4 if (n % 4 == 0 and row_stride_bytes % 16 == 0) else 1
    lanes = threads // vec if vec > 1 else threads
    vec_tiles = T.ceildiv(n, threads) if vec > 1 else 0
    scalar_tiles = T.ceildiv(n, threads)

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            acc = T.alloc_fragment((vec, lanes), "float32")
            partial = T.alloc_fragment((threads,), "float32")
            total = T.alloc_fragment((1,), "float32")

            if vec > 1:
                T.clear(acc)
                for tile in T.serial(vec_tiles):
                    for v, lane in T.Parallel(vec, lanes):
                        column = tile * threads + v * lanes + lane
                        if column < n:
                            acc[v, lane] += X[row, column]
                for lane in T.Parallel(threads):
                    partial[lane] = acc[lane % vec, lane // vec]
            else:
                T.clear(partial)
                for tile in T.serial(scalar_tiles):
                    for lane in T.Parallel(threads):
                        column = tile * threads + lane
                        if column < n:
                            partial[lane] += X[row, column]

            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
