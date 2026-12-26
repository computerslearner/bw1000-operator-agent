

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
    target = _target()

    @T.prim_func
    def softmax_fp16(
        x: T.Tensor((M, N), "float16"),
        y: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M, threads=tile) as bx:
            row = bx

            lane_max = T.alloc_fragment((tile,), "float32")
            lane_sum = T.alloc_fragment((tile,), "float32")
            lane_x = T.alloc_fragment((tile,), "float32")
            lane_new_max = T.alloc_fragment((tile,), "float32")
            lane_scaled_sum = T.alloc_fragment((tile,), "float32")
            lane_out = T.alloc_fragment((tile,), "float16")

            row_max_frag = T.alloc_fragment((1,), "float32")
            row_sum_frag = T.alloc_fragment((1,), "float32")

            row_max_shared = T.alloc_shared((1,), "float32")
            row_sum_shared = T.alloc_shared((1,), "float32")

            T.fill(lane_max, -1.0e30)
            T.fill(lane_sum, 0.0)

            for start in T.serial(0, N, tile):
                for i in T.Parallel(tile):
                    col = start + i
                    if col < N:
                        lane_x[i] = T.Cast("float32", x[row, col])
                    else:
                        lane_x[i] = -1.0e30

                for i in T.Parallel(tile):
                    lane_new_max[i] = T.max(lane_max[i], lane_x[i])

                for i in T.Parallel(tile):
                    old_max = lane_max[i]
                    new_max = lane_new_max[i]
                    lane_sum[i] = (
                        lane_sum[i] * T.exp(old_max - new_max)
                        + T.exp(lane_x[i] - new_max)
                    )

                for i in T.Parallel(tile):
                    lane_max[i] = lane_new_max[i]

            T.reduce_max(lane_max, row_max_frag, dim=0, clear=True)
            T.copy(row_max_frag, row_max_shared)

            for i in T.Parallel(tile):
                lane_scaled_sum[i] = lane_sum[i] * T.exp(
                    lane_max[i] - row_max_shared[0]
                )

            T.reduce_sum(lane_scaled_sum, row_sum_frag, dim=0, clear=True)
            T.copy(row_sum_frag, row_sum_shared)

            inv_sum = 1.0 / row_sum_shared[0]

            for start in T.serial(0, N, tile):
                for i in T.Parallel(tile):
                    col = start + i
                    if col < N:
                        value = T.exp(
                            T.Cast("float32", x[row, col]) - row_max_shared[0]
                        ) * inv_sum
                        lane_out[i] = T.Cast("float16", value)
                    else:
                        lane_out[i] = T.Cast("float16", 0.0)

                for i in T.Parallel(tile):
                    col = start + i
                    if col < N:
                        y[row, col] = lane_out[i]

    return tilelang.compile(softmax_fp16, target=target)


# END_GENERATED_MODULE