"""Pure-TileLang FP32 row-sum for BW1000: multi-row blocks (R rows per block).

Parent did one block per row with a predicated scalar column loop, which on
8192x128 emits 8192 tiny blocks (102 blocks/CU) and zero vector loads.
Here each block owns R contiguous rows (a contiguous R*n_bytes run in row-major
memory), accumulates them in one 2D fragment and performs exactly one
T.reduce_sum along dim=1.  Fully general: row tail guarded by `row < m`,
column tail guarded by `column < n`.
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    # Rows merged per block.  Derived from the shape only (never a fixed test
    # dimension): shrink R for small m so the grid always stays well above the
    # 80 CUs of gfx936.
    rows_per_block = 16
    while rows_per_block > 1 and (m + rows_per_block - 1) // rows_per_block < 320:
        rows_per_block //= 2

    # Column tile: power of two, never wider than the block so the parallel
    # loop maps cleanly onto lanes and contiguous in-row runs stay vectorizable.
    cols_per_tile = 128 if threads >= 128 else max(threads, 1)
    column_tiles = (n + cols_per_tile - 1) // cols_per_tile

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(T.ceildiv(m, rows_per_block), threads=threads) as bx:
            partial = T.alloc_fragment((rows_per_block, cols_per_tile), "float32")
            total = T.alloc_fragment((rows_per_block,), "float32")
            T.clear(partial)
            for tile in T.serial(column_tiles):
                for r, c in T.Parallel(rows_per_block, cols_per_tile):
                    row = bx * rows_per_block + r
                    column = tile * cols_per_tile + c
                    if row < m and column < n:
                        partial[r, c] += X[row, column]
            T.reduce_sum(partial, total, dim=1)
            for r in T.Parallel(rows_per_block):
                row = bx * rows_per_block + r
                if row < m:
                    Y[row, 0] = total[r]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
