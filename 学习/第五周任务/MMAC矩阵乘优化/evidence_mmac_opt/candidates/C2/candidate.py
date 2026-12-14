"""BW1000 FP16->FP32->FP16 MMAC candidate 2: LDS-budget-driven rectangular output tile dispatch.

Single factor vs the Monday parent: the large-shape branch's OUTPUT TILE GEOMETRY changes from
128x128x32 to 128x64x32. Nothing else moves -- same 256 threads, same tile_k = 32, same
T.serial K loop with copy/copy/gemm, same make_swizzled_layout annotations, same FP32 -> FP16
epilogue, same guarded K-tail path, same small-shape 64x64x32/128-thread branch, and the same
generic CU-based dispatch (no hardcoded 1024/2048).

Why this geometry: on this card LDS is the occupancy-limiting resource (64 KiB LDS per CU /
16 KiB per 128x128x32 block = 4 blocks/CU, tighter than 2560 threads/CU = 10 blocks at 256
threads and 196608 registers/CU ~ 5 blocks at 136 VGPR). C1 proved that spending the LDS
headroom on double buffering (16 -> 32 KiB) collapses L1 active from 52.9% to 30.2% and costs
0.569x wall. This candidate spends the same LDS budget in the opposite direction: a 128x64 tile
needs left 128x32 + right 32x64 = 12 KiB, lifting capacity to 5 blocks/CU, while its A-slab
reuse (64 columns) x B-slab reuse (128 rows) keeps global bytes per FLOP identical to 128x128.
It also doubles the grid to 512 blocks at 2048^3 (6.4 per CU), absorbing the ragged
3.2-blocks-per-CU remainder both parents pay, and shrinks the per-thread FP32 accumulator from
64 to 32 registers (136 VGPR -> ~104), which independently relaxes the register-file limit.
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

    # Generic CU-occupancy heuristic (unchanged from parent): the large branch is used only
    # when it fills >= 80 CUs.  Only the large branch's tile GEOMETRY differs in this candidate:
    # 128x64x32 instead of 128x128x32 (same 256 threads, same tile_k, same swizzle).
    blocks_large = ((m + 127) // 128) * ((n + 63) // 64)
    if blocks_large >= 80:
        tile_m, tile_n, tile_k, threads, swizzle = 128, 64, 32, 256, True
    else:
        tile_m, tile_n, tile_k, threads, swizzle = 64, 64, 32, 128, False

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
                for bk in T.serial(k // tile_k):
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
