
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

    # One block per row.  Use as many lanes as there are columns (rounded up to
    # a wave of 64) so that a row needs at most ceil(N / tile_n) column rounds
    # and, crucially, exactly ONE cross-lane reduction per row: every lane keeps
    # its own FP32 register accumulator across the column rounds.
    wave = 64
    tile_n = ((N + wave - 1) // wave) * wave
    if tile_n > 1024:
        tile_n = 1024
    if tile_n < wave:
        tile_n = wave
    block_threads = tile_n
    num_chunks = (N + tile_n - 1) // tile_n

    @T.prim_func
    def reduce_sum_fp16(
        x: T.Tensor((M, N), "float16"),
        output: T.Tensor((M, 1), "float32"),
    ):
        with T.Kernel(M, 1, threads=block_threads) as (bx, by):
            # Per-lane FP32 accumulator: no cross-lane traffic inside the loop.
            acc = T.alloc_fragment((tile_n,), "float32")
            partial = T.alloc_fragment((1,), "float32")

            T.fill(acc, 0.0)

            for chunk in T.serial(num_chunks):
                col = chunk * tile_n
                for j in T.Parallel(tile_n):
                    if col + j < N:
                        acc[j] = acc[j] + T.Cast("float32", x[bx, col + j])

            # Single tree reduction over the whole block, after all loads.
            T.reduce_sum(acc, partial, dim=0, clear=True)

            for i in T.Parallel(1):
                output[bx, 0] = partial[i]

    compiled = tilelang.compile(
        reduce_sum_fp16,
        target={"kind": "hcu", "mcpu": _target_arch()},
    )

    # Hoist every per-call check into unboxed closure locals: the shapes of D07
    # and D03 are host-bound, so Python work in the wrapper is on the critical
    # path.  A single tuple equality test fixes ndim, M and N at once.
    call = compiled.__call__
    expected_x = (M, N)
    expected_y = (M, 1)
    fp16 = torch.float16
    fp32 = torch.float32

    def kernel(x, output):
        if (
            x.shape != expected_x
            or output.shape != expected_y
            or x.dtype is not fp16
            or output.dtype is not fp32
        ):
            raise ValueError(
                f"expected contiguous {fp16} {(M, N)} and {fp32} {(M, 1)}, "
                f"got {x.dtype} {tuple(x.shape)} and {output.dtype} {tuple(output.shape)}"
            )
        return call(x, output)

    return kernel

# END_GENERATED_MODULE
