

import torch
import tilelang
import tilelang.language as T


def _arch() -> str:
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def build(M: int, N: int, block: int = 256, threads: int = 128):
    if M <= 0 or N <= 0:
        raise ValueError("M and N must be positive")
    if threads <= 0:
        raise ValueError("threads must be positive")

    # Logical lane width of the reduction geometry.  The physical tile is a
    # multiple of it, so shared slot i is owned by lane i % width and every
    # valid column is loaded, reduced and written exactly once.
    width = int(threads)
    if width <= 0:
        raise ValueError("threads must be positive")

    tile = max(int(block), width)
    tile = ((tile + width - 1) // width) * width
    num_tiles = (N + tile - 1) // tile

    # Physical launch width.  One block still owns exactly one row, so no
    # cross-block communication appears; only how many lanes share a row
    # changes.  Long rows get more waves so the same serial tile loop is
    # walked by more lanes at once.  The reduce operand keeps the parent
    # geometry (tile entries, tile/width entries per logical lane).
    launch_threads = width
    if N > 4 * width:
        launch_threads = min(4 * width, 512)

    # Neutral element for the maximum is only materialized in the FP32
    # scratch: FP16 cannot hold -3.4e38 as a literal, so the FP16 cache only
    # ever stores values copied from the input.
    neg_big = -3.4028234663852886e38

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=launch_threads) as row:
            # FP16 input tile: loaded once and reused by the sum and write
            # passes, so x is read from global memory twice instead of three
            # times per row.
            x_h = T.alloc_shared((tile,), "float16")

            # FP32 scratch, materialized one tile at a time for the two block
            # reductions.  Invalid tail slots hold the reduction identities
            # (-3.4e38 for the maximum, 0 for the sum).
            row_f32 = T.alloc_shared((tile,), "float32")

            # Row-wide broadcast statistics, published by the reduction
            # primitives and read by every lane before any write-back.
            row_max = T.alloc_shared((1,), "float32")
            row_sum = T.alloc_shared((1,), "float32")

            # Fragments used by the reduction primitives.
            max_frag = T.alloc_fragment((1,), "float32")
            sum_frag = T.alloc_fragment((1,), "float32")

            # ------------------------------------------------------------------
            # Pass 1: stable row maximum, plus the one-time global load of x.
            # ------------------------------------------------------------------
            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        x_h[i] = x[row, col]
                    else:
                        x_h[i] = x[row, 0]

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        row_f32[i] = T.Cast("float32", x_h[i])
                    else:
                        row_f32[i] = neg_big

                T.reduce_max(row_f32, max_frag, dim=0, clear=True)

                if tile_id == 0:
                    row_max[0] = max_frag[0]
                else:
                    row_max[0] = T.max(row_max[0], max_frag[0])

            # ------------------------------------------------------------------
            # Pass 2: exp(x - row_max) and the row sum, from the cached tile.
            # ------------------------------------------------------------------
            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        val = T.Cast("float32", x_h[i])
                        row_f32[i] = T.exp(val - row_max[0])
                    else:
                        row_f32[i] = 0.0

                T.reduce_sum(row_f32, sum_frag, dim=0, clear=True)

                if tile_id == 0:
                    row_sum[0] = sum_frag[0]
                else:
                    row_sum[0] = row_sum[0] + sum_frag[0]

            # ------------------------------------------------------------------
            # Pass 3: normalize with the FINAL row sum and write FP16 output.
            # No output is produced before every tile has contributed to
            # row_sum, so partial denominators cannot leak into any column.
            # ------------------------------------------------------------------
            inv_sum = 1.0 / row_sum[0]

            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        val = T.Cast("float32", x_h[i])
                        out_val = T.exp(val - row_max[0]) * inv_sum
                        y[row, col] = T.Cast("float16", out_val)

    return tilelang.compile(
        softmax_fp16,
        target={"kind": "hcu", "mcpu": _arch()},
    )


# END_GENERATED_MODULE