"""C2: HW-guided MMAC dispatch v2 (BW1000 gfx936, 80 CU, wave64, 64 KiB LDS/block).

Evidence-driven refinement of C1 (3-window audit: L1_sq gain 1.0525-1.0615x, S1_sq ~1.39x;
S2_narrow 0.76x and M4_oddK 0.65x regressions both isolated to the GUARDED path running
with the wide 128x64 tile):
- Large domain (blocks_128 >= 80): 128x128x32 th256 swizzled, panel raster 8
  (C1 paired gain 1.0525-1.0615x on L1_sq; PMC L2 hit 90.74%, L1 stall 14.52%).
- Mid domain with M divisible by the wide 128-row tile: 128x64x32 th256 swizzled, panel 8
  (micro-sweeps: M1_sq 1.0513x, S1_sq 1.46x, M2_wide 1.028x, M3_tall 1.029x).
- Mid domain not divisible by the wide tile (e.g. M=64): parent 64x64x32 th128 tile
  (C1: 128-row tile wasted half the rows at 0.76x).
- Any non-divisible M/N/K (K-tail 270/530/1040, M4_oddK K=1040): parent-equivalent
  guarded 64x64x32 th128 kernel with zero-padded ceildiv loop (C1: guarded 128x64 = 0.65x).
Tile choice uses only tile-divisibility and generic 80-CU block-fill counts, no shape constants.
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

    # Tile candidates (named tile geometry, not shape constants).
    wide_m, wide_n, lg_m, lg_n, tile_k = 128, 64, 128, 128, 32

    # Generic CU-fill heuristic on 80-CU gfx936: large 128x128 tiles only pay off
    # once they fill all CUs; below that, the wide 128x64 tile fills better.
    blocks_large = ((m + lg_m - 1) // lg_m) * ((n + lg_n - 1) // lg_n)
    use_large = blocks_large >= 80

    if use_large:
        tile_m, tile_n, threads = lg_m, lg_n, 256
    elif m % wide_m == 0:
        # Wide tile only where its rows are fully used (measured 1.03-1.46x family).
        tile_m, tile_n, threads = wide_m, wide_n, 256
    else:
        # Partial 128-row tile wastes MMA work (measured 0.76x) -> parent tile.
        tile_m, tile_n, threads = 64, 64, 128

    all_div = (m % tile_m == 0) and (n % tile_n == 0) and (k % tile_k == 0)

    if all_div:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                T.use_swizzle(panel_size=8)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})

    # Guarded path for any non-divisible M/N/K (incl. K % 32 != 0: 270/530/1040).
    # Pinned to the parent 64x64x32 th128 tile: C1 proved wide tiles in this guarded
    # kernel cost 0.65x wall (M4_oddK 51.0us vs 33.0us parent).
    g_m, g_n, g_k, g_th = 64, 64, 32, 128

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, g_n), T.ceildiv(m, g_m), threads=g_th) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((g_m, g_k), "float16")
            right = T.alloc_shared((g_k, g_n), "float16")
            acc = T.alloc_fragment((g_m, g_n), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, g_k)):
                for i, kk in T.Parallel(g_m, g_k):
                    gm = bm * g_m + i
                    gk = bk * g_k + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(g_k, g_n):
                    gk = bk * g_k + kk
                    gn = bn * g_n + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(g_m, g_n):
                gm = bm * g_m + i
                gn = bn * g_n + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})
