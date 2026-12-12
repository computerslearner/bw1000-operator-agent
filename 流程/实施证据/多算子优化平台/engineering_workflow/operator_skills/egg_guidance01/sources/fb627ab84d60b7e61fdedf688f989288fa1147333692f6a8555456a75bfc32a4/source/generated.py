

import torch
import tilelang
import tilelang.language as T


def _arch():
    try:
        return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception:
        return "gfx936"


def _ceil_div(a, b):
    return (int(a) + int(b) - 1) // int(b)


def _pick_tile(block, threads):
    try:
        block = int(block)
    except Exception:
        block = 256
    try:
        threads = int(threads)
    except Exception:
        threads = 128

    # Fixed physical tiles that are multiples of the 16x16x16 MMAC atom.
    # Correctness and layout stability are prioritized over throughput.
    block_m = 64
    block_n = 64
    block_k = 16

    if threads <= 32:
        block_m = 16
        block_n = 16
    elif threads <= 64:
        block_m = 32
        block_n = 32
    elif threads <= 128:
        block_m = 64
        block_n = 64
    else:
        block_m = 64
        block_n = 64

    if block <= 64:
        block_m = min(block_m, 16)
        block_n = min(block_n, 16)
    elif block <= 128:
        block_m = min(block_m, 32)
        block_n = min(block_n, 32)

    return block_m, block_n, block_k


def build(M, N, K, block=256, threads=128):
    M = int(M)
    N = int(N)
    K = int(K)
    block_m, block_n, block_k = _pick_tile(block, threads)

    grid_m = _ceil_div(M, block_m)
    grid_n = _ceil_div(N, block_n)
    k_tiles = _ceil_div(K, block_k)

    @T.prim_func
    def matmul_fp16(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(grid_n, grid_m, threads=threads) as (bx, by):
            # Compatibility shim for the installed HCU/DTK spelling mismatch.
            # It must terminate cleanly.
            T.import_source(
                "#define __builtin_hcu_mmac_f32_16x16x16_f16 "
                "__builtin_amdgcn_mmac_f32_16x16x16f16\n"
            )

            A_shared = T.alloc_shared((block_m, block_k), "float16")
            B_shared = T.alloc_shared((block_k, block_n), "float16")
            C_local = T.alloc_fragment((block_m, block_n), "float32")

            T.clear(C_local)

            for ko in T.serial(k_tiles):
                # Load A tile with neutral padding.
                for i, j in T.Parallel(block_m, block_k):
                    row = by * block_m + i
                    col = ko * block_k + j
                    safe_row = T.min(row, M - 1)
                    safe_col = T.min(col, K - 1)
                    val = A[safe_row, safe_col]
                    A_shared[i, j] = T.if_then_else(
                        row < M,
                        T.if_then_else(col < K, val, T.cast(0, "float16")),
                        T.cast(0, "float16"),
                    )

                # Load B tile with neutral padding.
                for i, j in T.Parallel(block_k, block_n):
                    row = ko * block_k + i
                    col = bx * block_n + j
                    safe_row = T.min(row, K - 1)
                    safe_col = T.min(col, N - 1)
                    val = B[safe_row, safe_col]
                    B_shared[i, j] = T.if_then_else(
                        row < K,
                        T.if_then_else(col < N, val, T.cast(0, "float16")),
                        T.cast(0, "float16"),
                    )

                # FP32 accumulation in C_local.
                T.gemm(A_shared, B_shared, C_local)

            # Contract rounding boundary: FP32 accumulator -> FP16 output.
            for i, j in T.Parallel(block_m, block_n):
                row = by * block_m + i
                col = bx * block_n + j
                if row < M:
                    if col < N:
                        C[row, col] = T.Cast("float16", C_local[i, j])

    return tilelang.compile(
        matmul_fp16,
        target={"kind": "hcu", "mcpu": _arch()},
    )


# END_GENERATED_MODULE