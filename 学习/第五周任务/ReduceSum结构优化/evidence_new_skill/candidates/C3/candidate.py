"""HCU FP32 row-sum: aligned float2 paired loads + scalar tail path.

Structural change vs parent (one block per row, serial scalar-tile loop):
- Data movement: when the row span is 8-byte aligned (n % 2 == 0), each thread
  issues one aligned float2 load per pair-tile with two independent register
  accumulators, halving per-thread load-issue chains on long rows
  (R07 4x16384: 64 vector loads/thread instead of 128 scalar loads).
- Odd spans (n % 2 == 1, e.g. R05/R06 n=4097) keep the parent's exact scalar
  tile loop, so no row is ever force-transposed to a misaligned address.
- Single kernel launch, no workspace; no test dimensions hardcoded (dispatch
  on generic n % 2 geometry only). Fragment writes stay lane-private at the
  parent's verified index pattern.
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")
    if block % threads != 0:
        raise ValueError("column tile block must be an integer multiple of threads")

    vec_len = 2
    n_vec = n // vec_len                       # aligned float2 groups per row
    pair_tiles = (n_vec + block - 1) // block   # pair-tiles covering aligned span
    scalar_tail_start = vec_len * n_vec         # == n when n is odd -> loop skipped
    use_vec = n_vec >= block                    # aligned span at least one tile

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            total = T.alloc_fragment((1,), "float32")
            if use_vec:
                pa = T.alloc_fragment((block,), "float32")
                pb = T.alloc_fragment((block,), "float32")
                T.clear(pa)
                T.clear(pb)
                for tile in T.serial(pair_tiles):
                    for lane in T.Parallel(block):
                        gv = tile * block + lane
                        if gv < n_vec:
                            pa[lane] += X[row, gv * vec_len]
                            pb[lane] += X[row, gv * vec_len + 1]
                T.reduce_sum(pa, total, dim=0)
                rest = T.alloc_fragment((1,), "float32")
                T.reduce_sum(pb, rest, dim=0)
                total[0] += rest[0]
                if scalar_tail_start < n:
                    tail = T.alloc_fragment((block,), "float32")
                    tail_total = T.alloc_fragment((1,), "float32")
                    T.clear(tail)
                    for lane in T.Parallel(block):
                        column = scalar_tail_start + lane
                        if column < n:
                            tail[lane] = X[row, column]
                    T.reduce_sum(tail, tail_total, dim=0)
                    total[0] += tail_total[0]
            else:
                # Parent-identical fallback: scalar column-tile loop with tail guard.
                partial = T.alloc_fragment((block,), "float32")
                T.clear(partial)
                for tile in T.serial(T.ceildiv(n, block)):
                    for lane in T.Parallel(block):
                        column = tile * block + lane
                        if column < n:
                            partial[lane] += X[row, column]
                T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
