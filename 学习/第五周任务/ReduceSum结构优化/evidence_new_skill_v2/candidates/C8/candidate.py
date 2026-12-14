"""HCU FP32 row-sum: single-kernel dual register accumulator streams.

Evidence that drove this route: C7 (split-K, 4 -> 64 blocks on R07) left the
split kernel at ~4 us and its merge kernel added another ~4 us, so per-dispatch
latency dominates and extra launches only inflate the full-call wall. This
candidate therefore keeps the parent's parallel mapping exactly (grid = m
blocks, threads=128, one launch, no workspace allocation) and restructures only
the in-thread data flow and reduction hierarchy:

  * data movement: each thread issues TWO independent load/accumulate streams
    over interleaved column tiles (acc_a over even tiles, acc_b over odd
    tiles), halving the serial trip count and doubling outstanding loads per
    thread instead of walking one 64-iteration dependent accumulator chain.
  * reduction hierarchy: the two register streams are merged IN-REGISTER into a
    single 1D partial fragment, then exactly ONE T.reduce_sum runs for the whole
    kernel (skill rule 4; week-5 C3 failed by calling reduce twice).
  * tail: every load keeps an explicit `if column < n` scalar guard.

Geometries whose column-tile count is odd (R05 1x4097 and R06 128x4097 -> 17
tiles) get the frozen parent single-kernel graph and the compiled callable is
returned directly, so their device graph, launch sequence and allocation profile
stay byte-identical to the parent. No test dimensions are hardcoded; the branch
uses only n, block and the tile count.
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    tiles = -(-n // block)
    # Pairing only pays when there are at least two tiles to interleave; odd
    # tile counts keep the frozen parent graph (also covers R05/R06 at 17 tiles).
    use_dual = bool(tiles >= 2 and tiles % 2 == 0)

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    target_hcu = {"kind": "hcu", "mcpu": arch}

    if not use_dual:
        # ---- frozen parent path: one block per row, serial column-tile loop ----
        @T.prim_func
        def main_parent(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
            with T.Kernel(m, threads=threads) as row:
                partial = T.alloc_fragment((block,), "float32")
                total = T.alloc_fragment((1,), "float32")
                T.clear(partial)
                for tile in T.serial(tiles):
                    for lane in T.Parallel(block):
                        column = tile * block + lane
                        if column < n:
                            partial[lane] += X[row, column]
                T.reduce_sum(partial, total, dim=0)
                Y[row, 0] = total[0]

        return tilelang.compile(main_parent, target=target_hcu)

    # ---- long-row path: two independent register streams, one block reduce ----
    @T.prim_func
    def main_dual(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            acc_a = T.alloc_fragment((block,), "float32")
            acc_b = T.alloc_fragment((block,), "float32")
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(acc_a)
            T.clear(acc_b)
            for tile in T.serial(tiles // 2):
                for lane in T.Parallel(block):
                    column_a = (2 * tile) * block + lane
                    if column_a < n:
                        acc_a[lane] += X[row, column_a]
                for lane in T.Parallel(block):
                    column_b = (2 * tile + 1) * block + lane
                    if column_b < n:
                        acc_b[lane] += X[row, column_b]
            # merge the two register streams in-thread: one 1D fragment, then a
            # single block-wide reduction (never two AllReduces).
            for lane in T.Parallel(block):
                partial[lane] = acc_a[lane] + acc_b[lane]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(main_dual, target=target_hcu)
