"""Auto-composed BW1000 FP16->FP32->FP16 MMAC kernel (per-shape best dispatch).

Mid-range (blocks_128 < 80): 128x128x32, threads=256, stages=1, swizzle=True, panel=8, policy=Square, k_pack=1, vec_epi=False
Large-range (blocks_128 >= 80): 128x128x32, threads=256, stages=1, swizzle=True, panel=8, policy=Square, k_pack=1, vec_epi=False
"""
import torch
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""


def _build_mid(m, k, n, arch):
    all_div = (m % 128 == 0) and (n % 128 == 0) and (k % 32 == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 128, m // 128, threads=256) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                T.use_swizzle(panel_size=8)
                left = T.alloc_shared((128, 32), "float16")
                right = T.alloc_shared((32, 128), "float16")
                acc = T.alloc_fragment((128, 128), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // 32):
                    T.copy(A[bm * 128, bk * 32], left)
                    T.copy(B[bk * 32, bn * 128], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(128, 128):
                    C[bm * 128 + i, bn * 128 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_fast, target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, 128), T.ceildiv(m, 128), threads=256) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((128, 32), "float16")
            right = T.alloc_shared((32, 128), "float16")
            acc = T.alloc_fragment((128, 128), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, 32)):
                for i, kk in T.Parallel(128, 32):
                    gm = bm * 128 + i
                    gk = bk * 32 + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 128):
                    gk = bk * 32 + kk
                    gn = bn * 128 + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(128, 128):
                gm = bm * 128 + i
                gn = bn * 128 + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})


def _build_large(m, k, n, arch):
    all_div = (m % 128 == 0) and (n % 128 == 0) and (k % 32 == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // 128, m // 128, threads=256) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                T.use_swizzle(panel_size=8)
                left = T.alloc_shared((128, 32), "float16")
                right = T.alloc_shared((32, 128), "float16")
                acc = T.alloc_fragment((128, 128), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // 32):
                    T.copy(A[bm * 128, bk * 32], left)
                    T.copy(B[bk * 32, bn * 128], right)
                    T.gemm(left, right, acc, policy=T.GemmWarpPolicy.Square, k_pack=1)
                for i, j in T.Parallel(128, 128):
                    C[bm * 128 + i, bn * 128 + j] = T.Cast("float16", acc[i, j])
        return tilelang.compile(gemm_fast, target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, 128), T.ceildiv(m, 128), threads=256) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared((128, 32), "float16")
            right = T.alloc_shared((32, 128), "float16")
            acc = T.alloc_fragment((128, 128), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, 32)):
                for i, kk in T.Parallel(128, 32):
                    gm = bm * 128 + i
                    gk = bk * 32 + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel(32, 128):
                    gk = bk * 32 + kk
                    gn = bn * 128 + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel(128, 128):
                gm = bm * 128 + i
                gn = bn * 128 + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={"kind": "hcu", "mcpu": arch})


_LARGE_TILE_M = 128
_LARGE_TILE_N = 128
_CU_THRESHOLD = 80


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    if blocks_128 >= _CU_THRESHOLD and m >= _LARGE_TILE_M and n >= _LARGE_TILE_N:
        return _build_large(m, k, n, arch)
    return _build_mid(m, k, n, arch)
