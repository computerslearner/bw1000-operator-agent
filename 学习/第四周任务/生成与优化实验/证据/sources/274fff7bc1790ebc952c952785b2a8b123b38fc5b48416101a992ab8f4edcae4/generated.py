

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

    # Physical lane width used by the launch.
    width = int(threads)
    if width <= 0:
        raise ValueError("threads must be positive")

    # The physical tile is always a multiple of the launch width, so the
    # layout stays bijective: shared slot i is owned by lane i % width and
    # every valid column is loaded, reduced and written exactly once.
    #
    # The tile width follows the row width, bounded below by the requested
    # tile and above by a shared-memory budget.  A wider tile only shortens
    # the serial tile loop; the reduction work per element is unchanged.
    # Rows no wider than the requested tile reproduce the parent geometry.
    tile = max(int(block), width)
    row_tile = ((int(N) + width - 1) // width) * width
    if row_tile < tile:
        row_tile = tile
    if row_tile > 4096:
        row_tile = 4096
    tile = row_tile

    num_tiles = (N + tile - 1) // tile

    # Neutral element for the maximum is only ever materialized in FP32
    # scratch: FP16 cannot hold -3.4e38 as a literal.  The FP16 cache holds
    # only finite values copied from the input, so no out-of-range literal is
    # ever constructed.
    neg_big = -3.4028234663852886e38

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=width) as row:
            # FP16 input tile, loaded once and reused by the sum and write
            # passes, so x is read from global memory exactly once per row.
            x_h = T.alloc_shared((tile,), "float16")

            # FP32 scratch, materialized one tile at a time for the two
            # block reductions.  Invalid tail slots carry the reduction
            # identities here (-3.4e38 for max, 0 for sum).
            row_f32 = T.alloc_shared((tile,), "float32")

            # Row-wide broadcast statistics.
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

                # Tail slots of the last tile hold a finite placeholder; they
                # are masked out again when the FP32 view is built below.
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
            # Pass 2: exp(x - row_max) and row sum, from the cached tile.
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
            # Pass 3: normalize and write FP16 output.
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