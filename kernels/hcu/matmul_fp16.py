"""FP16 GEMM using shared tiles and FP32 scalar accumulation."""
import torch
import tilelang
import tilelang.language as T


def build(m, n, k, *, block=256, threads=128):
    tile_m = 16
    tile_n = 16
    tile_k = 16

    @T.prim_func
    def main(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
             C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(m, tile_m), T.ceildiv(n, tile_n), threads=threads) as (bm, bn):
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            accum = T.alloc_fragment((tile_m, tile_n), "float32")
            T.clear(accum)
            for bk in T.serial(T.ceildiv(k, tile_k)):
                for i, j in T.Parallel(tile_m, tile_k):
                    mi, ki = bm * tile_m + i, bk * tile_k + j
                    left[i, j] = T.if_then_else(mi < m and ki < k, A[mi, ki], T.Cast("float16", 0))
                for i, j in T.Parallel(tile_k, tile_n):
                    ki, ni = bk * tile_k + i, bn * tile_n + j
                    right[i, j] = T.if_then_else(ki < k and ni < n, B[ki, ni], T.Cast("float16", 0))
                for v in T.serial(tile_k):
                    for i, j in T.Parallel(tile_m, tile_n):
                        accum[i, j] += T.Cast("float32", left[i, v]) * T.Cast("float32", right[v, j])
            for i, j in T.Parallel(tile_m, tile_n):
                mi, ni = bm * tile_m + i, bn * tile_n + j
                if mi < m and ni < n:
                    C[mi, ni] = T.Cast("float16", accum[i, j])

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": architecture})
