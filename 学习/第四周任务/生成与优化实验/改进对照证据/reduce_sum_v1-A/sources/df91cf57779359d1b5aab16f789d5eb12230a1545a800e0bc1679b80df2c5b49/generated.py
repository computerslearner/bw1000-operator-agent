

import torch
import tilelang
import tilelang.language as T


def _target_arch() -> str:
    try:
        return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception:
        return "gfx936"


def build(M: int, N: int, block: int = 256, threads: int = 128):
    if M <= 0 or N <= 0:
        raise ValueError("M and N must be positive")
    if threads <= 0:
        raise ValueError("threads must be positive")

    M = int(M)
    N = int(N)
    block = int(block)
    threads = int(threads)

    # Use a physical reduction tile that is safe for the installed HCU layout
    # pass.  The task values correctness over speed, so one row per block is
    # sufficient and avoids cross-block reduction.
    tile_n = 128 if threads >= 128 else threads
    if tile_n <= 0:
        tile_n = 1
    num_chunks = (N + tile_n - 1) // tile_n

    @T.prim_func
    def reduce_sum_fp16(
        x: T.Tensor((M, N), "float16"),
        output: T.Tensor((M, 1), "float32"),
    ):
        with T.Kernel(M, 1, threads=threads) as (bx, by):
            vals = T.alloc_fragment((tile_n,), "float32")
            partial = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1,), "float32")

            T.clear(acc)

            for chunk in T.serial(num_chunks):
                col = chunk * tile_n

                T.fill(vals, 0.0)

                for j in T.Parallel(tile_n):
                    if col + j < N:
                        vals[j] = T.Cast("float32", x[bx, col + j])

                T.reduce_sum(vals, partial, dim=0, clear=True)

                for i in T.Parallel(1):
                    acc[i] = acc[i] + partial[i]

            for i in T.Parallel(1):
                output[bx, 0] = acc[i]

    compiled = tilelang.compile(
        reduce_sum_fp16,
        target={"kind": "hcu", "mcpu": _target_arch()},
    )

    def kernel(x, output):
        if x.ndim != 2:
            raise ValueError("x must be a 2-D tensor")
        if output.ndim != 2:
            raise ValueError("output must be a 2-D tensor")
        if x.shape != (M, N):
            raise ValueError(f"x shape mismatch: expected {(M, N)}, got {tuple(x.shape)}")
        if output.shape != (M, 1):
            raise ValueError(
                f"output shape mismatch: expected {(M, 1)}, got {tuple(output.shape)}"
            )
        if x.dtype != torch.float16:
            raise ValueError("x must be float16")
        if output.dtype != torch.float32:
            raise ValueError("output must be float32")
        if not x.is_contiguous():
            raise ValueError("x must be contiguous")
        if not output.is_contiguous():
            raise ValueError("output must be contiguous")
        return compiled(x, output)

    return kernel


# END_GENERATED_MODULE