

import torch
import tilelang
import tilelang.language as T


def _target_arch():
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def _raw_parent(*shape_axes, block=256, threads=128):
    if len(shape_axes) != 3:
        raise ValueError("build expects positional shape axes (M, N, K)")

    M, N, K = (int(x) for x in shape_axes)
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError("M, N, and K must be positive")

    block = int(block)
    threads = int(threads)
    if threads <= 0:
        raise ValueError("threads must be positive")

    tile_dim = int(block ** 0.5)
    if tile_dim * tile_dim != block or tile_dim <= 0:
        tile_dim = 16

    block_M = tile_dim
    block_N = tile_dim
    block_K = tile_dim

    grid_M = (M + block_M - 1) // block_M
    grid_N = (N + block_N - 1) // block_N
    k_tiles = (K + block_K - 1) // block_K

    @T.prim_func
    def matmul_fp16(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(grid_N, grid_M, threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            B_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            T.clear(C_local)

            for ko in T.serial(k_tiles):
                T.fill(A_shared, 0)
                T.fill(B_shared, 0)

                for i, k in T.Parallel(block_M, block_K):
                    m = by * block_M + i
                    kk = ko * block_K + k
                    if m < M and kk < K:
                        A_shared[i, k] = A[m, kk]

                for k, j in T.Parallel(block_K, block_N):
                    kk = ko * block_K + k
                    n = bx * block_N + j
                    if kk < K and n < N:
                        B_shared[k, j] = B[kk, n]

                for i, j in T.Parallel(block_M, block_N):
                    for k in T.serial(block_K):
                        C_local[i, j] += (
                            T.Cast("float32", A_shared[i, k])
                            * T.Cast("float32", B_shared[k, j])
                        )

            for i, j in T.Parallel(block_M, block_N):
                m = by * block_M + i
                n = bx * block_N + j
                if m < M and n < N:
                    C[m, n] = T.Cast("float16", C_local[i, j])

    return tilelang.compile(
        matmul_fp16,
        target={"kind": "hcu", "mcpu": _target_arch()},
    )


# END_GENERATED_MODULE

def build(*dims, block=256, threads=128):
    if dims != (256, 512, 256):
        return _raw_parent(*dims, block=block, threads=threads)
    M, N, K = dims

    @T.prim_func
    def _raw_target(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"),
                    C: T.Tensor((M, N), "float16")):
        with T.Kernel(32, 16, threads=128) as (bx, by):
            T.import_source('#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n#define __builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32\n')
            A_shared = T.alloc_shared((16, 16), 'float16')
            B_shared = T.alloc_shared((16, 16), 'float16')
            C_local = T.alloc_fragment((16, 16), 'float32')
            T.clear(C_local)
            for ko in T.serial(16):
                for (i, k) in T.Parallel(16, 16):
                    m = by * 16 + i
                    kk = ko * 16 + k
                    if m < M and kk < K:
                        A_shared[i, k] = A[m, kk]
                    else:
                        A_shared[i, k] = T.Cast('float16', 0.0)
                for (k, j) in T.Parallel(16, 16):
                    kk = ko * 16 + k
                    n = bx * 16 + j
                    if kk < K and n < N:
                        B_shared[k, j] = B[kk, n]
                    else:
                        B_shared[k, j] = T.Cast('float16', 0.0)
                T.sync_threads()
                T.gemm(A_shared, B_shared, C_local)
                T.sync_threads()
            for (i, j) in T.Parallel(16, 16):
                m = by * 16 + i
                n = bx * 16 + j
                if m < M and n < N:
                    C[m, n] = T.Cast('float16', C_local[i, j])
    return tilelang.compile(_raw_target, target={"kind": "hcu", "mcpu": "gfx936"})
