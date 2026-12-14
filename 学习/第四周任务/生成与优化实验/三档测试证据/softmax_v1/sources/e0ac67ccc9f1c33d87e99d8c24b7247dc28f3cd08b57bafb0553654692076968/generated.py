
import torch
import tilelang
import tilelang.language as T


def _target():
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception:
        arch = "gfx936"
    return {"kind": "hcu", "mcpu": arch}


def build(M, N, block=256, threads=128):
    if M <= 0 or N <= 0:
        raise ValueError("M and N must be positive")
    if threads <= 0:
        raise ValueError("threads must be positive")

    tile = int(threads)
    # Columns owned by one thread: thread tid owns tid, tid+tile, tid+2*tile, ...
    slots = (int(N) + tile - 1) // tile
    target = _target()

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=tile) as bx:
            row = bx

            # Per-thread private FP32 storage: input values, then exp(x - row_max).
            vals = T.alloc_local((slots,), "float32")

            # One slot per thread; every thread only ever indexes its own slot.
            slot_max = T.alloc_shared((tile,), "float32")
            slot_sum = T.alloc_shared((tile,), "float32")
            row_max_frag = T.alloc_fragment((1,), "float32")
            row_sum_frag = T.alloc_fragment((1,), "float32")
            row_max_shared = T.alloc_shared((1,), "float32")
            row_sum_shared = T.alloc_shared((1,), "float32")

            # ---- pass 1: single global read of this row, per-thread maximum ----
            for k in T.unroll(slots):
                col = tid_of(bx, tile) + k * tile
                if col < N:
                    vals[k] = T.Cast("float32", x[row, col])
                else:
                    vals[k] = -1.0e30

            for k in T.unroll(slots):
                slot_max[tid_of(bx, tile)] = -1.0e30

            for k in T.unroll(slots):
                t0 = tid_of(bx, tile)
                slot_max[t0] = T.max(slot_max[t0], vals[k])

            T.sync_threads()

            T.reduce_max(slot_max, row_max_frag, dim=0, clear=True)
            T.copy(row_max_frag, row_max_shared)
            T.sync_threads()

            # ---- pass 2: one exp per column, reused for denominator and output ----
            for k in T.unroll(slots):
                slot_sum[tid_of(bx, tile)] = 0.0

            for k in T.unroll(slots):
                e = T.exp(vals[k] - row_max_shared[0])
                vals[k] = e
                t1 = tid_of(bx, tile)
                slot_sum[t1] = slot_sum[t1] + e

            T.sync_threads()

            T.reduce_sum(slot_sum, row_sum_frag, dim=0, clear=True)
            T.copy(row_sum_frag, row_sum_shared)
            T.sync_threads()

            inv_sum = 1.0 / row_sum_shared[0]

            # ---- pass 3: write back exactly the columns this thread owns ----
            for k in T.unroll(slots):
                col2 = tid_of(bx, tile) + k * tile
                if col2 < N:
                    y[row, col2] = T.Cast("float16", vals[k] * inv_sum)

    return tilelang.compile(softmax_fp16, target=target)


def tid_of(bx, tile):
    raise RuntimeError("placeholder")


# END_GENERATED_MODULE
