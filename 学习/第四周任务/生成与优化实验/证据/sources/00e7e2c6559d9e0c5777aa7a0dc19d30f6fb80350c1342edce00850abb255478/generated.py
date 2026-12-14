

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

    # Logical lane width used by the reduction geometry.  The physical tile is
    # a multiple of this width, so shared slot i is always owned by lane i %
    # width and every valid column is loaded, reduced and written once.
    width = int(threads)
    if width <= 0:
        raise ValueError("threads must be positive")

    tile = max(int(block), width)
    tile = ((tile + width - 1) // width) * width
    num_tiles = (N + tile - 1) // tile

    # Physical launch width.  One block still owns exactly one row, so no
    # cross-block communication is introduced; only the number of lanes that
    # share a row grows.  Long rows get more waves so that the serial tile
    # loop is walked by more lanes at the same time.  The reduce operand keeps
    # its proven shape (tile entries over `width` logical lanes), so the
    # per-lane reduction work is identical to the parent.
    launch_threads = width
    if N > 4 * width:
        launch_threads = min(4 * width, 512)

    neg_big = -3.4028234663852886e38

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=launch_threads) as row:
            # FP32 row scratch, materialized one tile at a time for the two
            # block reductions.  Invalid tail slots hold the reduction
            # identities (-3.4e38 for the maximum, 0 for the sum).
            row_f32 = T.alloc_shared((tile,), "float32")

            # Row-wide broadcast statistics, visible to every lane after the
            # reduction primitives publish their results.
            row_max = T.alloc_shared((1,), "float32")
            row_sum = T.alloc_shared((1,), "float32")

            # Fragments used by the reduction primitives.
            max_frag = T.alloc_fragment((1,), "float32")
            sum_frag = T.alloc_fragment((1,), "float32")

            # ------------------------------------------------------------------
            # Pass 1: stable row maximum.
            # ------------------------------------------------------------------
            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        row_f32[i] = T.Cast("float32", x[row, col])
                    else:
                        row_f32[i] = neg_big

                T.reduce_max(row_f32, max_frag, dim=0, clear=True)

                if tile_id == 0:
                    row_max[0] = max_frag[0]
                else:
                    row_max[0] = T.max(row_max[0], max_frag[0])

            # ------------------------------------------------------------------
            # Pass 2: exp(x - row_max), its row sum, then normalize and write.
            # The exponentials stay in the FP32 scratch, so x is read from
            # global memory twice instead of three times and no second full
            # row of storage is needed.
            # ------------------------------------------------------------------
            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        val = T.Cast("float32", x[row, col])
                        row_f32[i] = T.exp(val - row_max[0])
                    else:
                        row_f32[i] = 0.0

                T.reduce_sum(row_f32, sum_frag, dim=0, clear=True)

                if tile_id == 0:
                    row_sum[0] = sum_frag[0]
                else:
                    row_sum[0] = row_sum[0] + sum_frag[0]

                inv_sum = 1.0 / row_sum[0]

                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        y[row, col] = T.Cast("float16", row_f32[i] * inv_sum)

    return tilelang.compile(
        softmax_fp16,
        target={"kind": "hcu", "mcpu": _arch()},
    )


# END_GENERATED_MODULE