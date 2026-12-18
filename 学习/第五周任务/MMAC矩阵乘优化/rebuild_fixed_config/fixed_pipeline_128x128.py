"""BW1000 FP16->FP32->FP16 MMAC candidate 1: 2-stage K-dimension software pipeline.

Single factor vs the Monday parent: on the divisible path the K loop changes from
`for bk in T.serial(k // tile_k)` (copy A -> copy B -> gemm strictly serialized, so the
global->LDS copies of a K tile are never overlapped with MMAC issue) to
`for bk in T.Pipelined(k // tile_k, num_stages=2)` (double-buffered left/right tiles, so the
bk+1 global->LDS copies are issued while the MMACs consume stage bk).

Everything else is kept byte-comparable to the parent:
- fixed mainline configuration: 128x128x32, 256 threads, swizzled LDS for both task shapes;
  no shape-based tile/backend dispatch is used;
- same tile_k = 32, same swizzle annotations, same epilogue FP32 -> FP16 rounding;
- the non-divisible / K % 32 != 0 guarded tail path is unchanged (zero-padded shared tiles),
  so 270 / 530 / 1040 K shapes keep the parent's exact numerics.
"""
import torch
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    # Fixed mainline configuration: one TileLang mechanism across both task shapes.
    # The 128x128x32 / 256-thread / swizzled layout is intentionally fixed;
    # shape-specific tile selection belongs to the separate extension study.
    tile_m, tile_n, tile_k, threads, swizzle = 128, 128, 32, 256, True

    all_div = (m % tile_m == 0) and (n % tile_n == 0) and (k % tile_k == 0)

    if all_div:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                if swizzle:
                    T.annotate_layout({
                        left: tilelang.layout.make_swizzled_layout(left),
                        right: tilelang.layout.make_swizzled_layout(right),
                    })
                T.clear(acc)
                # SINGLE FACTOR: 2-stage software pipeline over K (double-buffered LDS tiles).
                for bk in T.Pipelined(k // tile_k, num_stages=2):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})

    # Guarded path for non-divisible M/N/K (including K % 32 != 0): identical to parent.
    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, tile_n), T.ceildiv(m, tile_m), threads=threads) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            acc = T.alloc_fragment((tile_m, tile_n), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, tile_k)):
                for i, kk in T.Parallel(tile_m, tile_k):
                    gm = bm * tile_m + i
                    gk = bk * tile_k + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(tile_k, tile_n):
                    gk = bk * tile_k + kk
                    gn = bn * tile_n + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(tile_m, tile_n):
                gm = bm * tile_m + i
                gn = bn * tile_n + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})
