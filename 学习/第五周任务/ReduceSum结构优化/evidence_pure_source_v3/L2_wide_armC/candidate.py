"""HCU FP32 row-sum: one block per row, branch-free T.copy vector-load main loop + scalar tail.

Parent structure kept (grid = m blocks, 128 threads, exactly one T.reduce_sum), but the
guarded scalar per-element column read is replaced by:
  1) a branch-free main loop that bulk-copies an aligned tile of `tile_cols` columns
     (4 contiguous floats per thread) into a fragment with T.copy, so the HCU backend can
     emit 128-bit global_load_dwordx4, and accumulates it into one register accumulator;
  2) a scalar tail loop with an explicit `column < n` guard for non-divisible n (e.g. 4097);
  3) a single T.reduce_sum over the merged 1D fragment.
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=1024, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")
    if block % threads != 0:
        raise ValueError("column tile must be an exact multiple of the thread count")

    full_tiles = n // block             # branch-free tiles (no tail inside)
    tail_base = full_tiles * block      # first column covered by the guarded tail loop

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            window = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(full_tiles):
                T.copy(X[row, tile * block:(tile + 1) * block], window)
                for column in T.Parallel(block):
                    partial[column] += window[column]
            for column in T.Parallel(block):
                address = tail_base + column
                if address < n:
                    partial[column] += X[row, address]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
