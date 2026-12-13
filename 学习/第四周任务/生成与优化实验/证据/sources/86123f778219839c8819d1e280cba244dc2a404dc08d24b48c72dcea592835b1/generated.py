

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

    # Keep a bounded physical tile.  The tile is always a multiple of the
    # launch width, which avoids non-bijective tail layouts.  Bounds checks
    # and neutral padding make arbitrary N safe.
    tile = int(block)
    if tile < threads:
        tile = threads
    tile = ((tile + threads - 1) // threads) * threads

    num_tiles = (N + tile - 1) // tile

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=threads) as row:
            # Shared row storage in FP32.  This is the only place where the
            # row is materialized; all arithmetic below is FP32.
            row_f32 = T.alloc_shared((tile,), "float32")

            # Per-thread partial statistics.  One element per physical thread.
            max_part = T.alloc_shared((threads,), "float32")
            sum_part = T.alloc_shared((threads,), "float32")

            # Row-wide broadcast statistics.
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
                # This avoids storing a second full row and keeps the
                # normalization numerator and denominator in FP32.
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