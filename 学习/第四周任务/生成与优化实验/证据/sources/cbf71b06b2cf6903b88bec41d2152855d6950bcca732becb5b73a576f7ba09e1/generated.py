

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
    # cross-block communication and no extra buffer appears; only how many
    # lanes share a row changes.  Long rows get more waves so that the same
    # serial tile loop is walked by more lanes at once, while the reduce
    # operand keeps the parent geometry (tile entries, tile/width entries per
    # logical lane).  Short rows keep the parent launch bit for bit.
    launch_threads = width
    if N > 4 * width:
        launch_threads = min(4 * width, 512)

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=launch_threads) as row:
            # Shared row storage in FP32.  This is the only place where the
            # row is materialized; it never survives a pass boundary, so no
            # pass can observe a tile written by a later tile.  Invalid tail
            # slots hold the reduction identities (-3.4e38 / 0).
            row_f32 = T.alloc_shared((tile,), "float32")

            # Per-thread partial statistics.  One element per physical thread.
            max_part = T.alloc_shared((threads,), "float32")
            sum_part = T.alloc_shared((threads,), "float32")

            # Row-wide broadcast statistics, published by the reduction
            # primitives and read by every lane before any write-back.
            row_max = T.alloc_shared((1,), "float32")
            row_sum = T.alloc_shared((1,), "float32")

            # Fragments used by the reduction primitives.
            max_frag = T.alloc_fragment((1,), "float32")
            sum_frag = T.alloc_fragment((1,), "float32")

            # ------------------------------------------------------------------
            # Pass 1: stable row maximum.
            # ------------------------------------------------------------------
            T.fill(max_part, -3.4028234663852886e38)

            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                # Load one bounded tile into FP32 shared memory.  Invalid
                # lanes are filled with -inf so they cannot affect max.
                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        row_f32[i] = T.Cast("float32", x[row, col])
                    else:
                        row_f32[i] = -3.4028234663852886e38

                # Reduce the whole padded tile directly to one FP32 value.
                T.reduce_max(row_f32, max_frag, dim=0, clear=True)

                # Keep the running row maximum.
                if tile_id == 0:
                    row_max[0] = max_frag[0]
                else:
                    row_max[0] = T.max(row_max[0], max_frag[0])

            # ------------------------------------------------------------------
            # Pass 2: exp(x - row_max) and row sum.
            # ------------------------------------------------------------------
            T.fill(sum_part, 0.0)

            for tile_id in T.serial(num_tiles):
                base = tile_id * tile

                # Reload and exponentiate with the final stable maximum.
                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        val = T.Cast("float32", x[row, col])
                        row_f32[i] = T.exp(val - row_max[0])
                    else:
                        row_f32[i] = 0.0

                # Reduce the whole padded tile directly to one FP32 value.
                T.reduce_sum(row_f32, sum_frag, dim=0, clear=True)

                # Accumulate the row sum.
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

                # Recompute exp in FP32 and multiply by the reciprocal sum.
                # Every tile has contributed to row_sum before this pass runs,
                # so no column can be normalized by a partial denominator.
                for i in T.Parallel(tile):
                    col = base + i
                    if col < N:
                        val = T.Cast("float32", x[row, col])
                        out_val = T.exp(val - row_max[0]) * inv_sum
                        y[row, col] = T.Cast("float16", out_val)

    return tilelang.compile(
        softmax_fp16,
        target={"kind": "hcu", "mcpu": _arch()},
    )


# END_GENERATED_MODULE