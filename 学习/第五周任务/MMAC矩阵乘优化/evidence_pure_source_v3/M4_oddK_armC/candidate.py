"""BW1000 FP16->FP32->FP16 MMAC candidate: branch-free K main loop + single guarded K tail.

Same shape-dispatch heuristic as the parent (generic CU-fill rule, no hardcoded test dims), but the
odd-K regime (K % tile_k != 0) no longer pays a predicated element-wise copy for the WHOLE K loop:
  * the first (k // tile_k) K tiles use branch-free `T.copy` (wide global loads) + `T.gemm`,
  * only the final remainder tile (rem_k = k % tile_k, zero-padded past K) uses the guarded copy.
The fast path also annotates both shared operands with make_swizzled_layout so matrix-core operands
are fetched with wide ds_read_b64 instead of 16-bit ds_read_u16 (parent ISA: 32 narrow vs 2 wide).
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

    # Generic CU-occupancy heuristic: use 128x128 tile when it fills >= 80 CUs, else 64x64.
    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    if blocks_128 >= 80:
        tile_m, tile_n, tile_k, threads, swizzle = 128, 128, 32, 256, True
    else:
        tile_m, tile_n, tile_k, threads, swizzle = 64, 64, 32, 128, True

    m_div = (m % tile_m == 0) and (n % tile_n == 0)
    k_tiles = k // tile_k
    rem_k = k - k_tiles * tile_k

    if m_div and rem_k == 0:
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
                for bk in T.serial(k_tiles):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})

    if m_div:
        # Odd-K regime: branch-free main K loop + ONE zero-padded tail K tile.
        @T.prim_func
        def gemm_ktail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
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
                for bk in T.serial(k_tiles):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                kb = k_tiles * tile_k
                for i, kk in T.Parallel(tile_m, tile_k):
                    gm = bm * tile_m + i
                    gk = kb + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(tile_k, tile_n):
                    gk = kb + kk
                    gn = bn * tile_n + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])

        return tilelang.compile(gemm_ktail, target={"kind": "hcu", "mcpu": arch})

    # Guarded path for non-divisible M/N (kept from parent, fully general).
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
