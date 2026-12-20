"""BW1000 FP16->FP32->FP16 MMAC with generic shape dispatch + pure-TileLang 2-stage Split-K.

Hardware-driven change (evidence parent_profile_S2_narrow): the parent's 64x64x32 MMAC
dispatch leaves the narrow/deep-K regime at grid_blocks=8 on 80 CUs (10% fill) with 32
serialized K-tiles per block and global_vec_loads=0, i.e. latency-bound, not
compute/register/LDS bound (VGPR=88, LDS=8KiB, scratch=0, bank_conflict=0%).
For that regime only, this module runs a pure TileLang two-stage split-K:
  stage 1: 3D grid (n/BN, m/BM, split_k) MMAC blocks accumulate their K-chunk in FP32 and
           write partial[sk, m, n] (FP32, no atomics, no cross-CU sync);
  stage 2: one block per output sub-tile loads the split_k partials into a fragment and
           merges them with a single in-thread T.reduce_sum before the FP16 store.
All other regimes keep the verified parent dispatch (128x128x32/256T swizzled when the
128x128 grid fills >=80 CUs, else 64x64x32/128T) and the guarded K%tile_k != 0 tail path.
"""
import torch
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""


def _pick_tile(m, n):
    """Generic CU-occupancy heuristic (no shape constants): 128x128 tile only if it fills >=80 CUs."""
    if ((m + 127) // 128) * ((n + 127) // 128) >= 80:
        return 128, 128, 32, 256, True
    return 64, 64, 32, 128, False


def _split_k_factor(m, n, k, block_m, block_n, block_k):
    """Generic arithmetic: grow the block count out of CU under-fill while keeping every
    K-chunk at least 4 K-tiles deep so the second launch is worth its dispatch floor."""
    base = max(1, ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n))
    by_depth = max(1, (k // block_k) // 4)          # k_chunk >= 4 * tile_k
    by_band = max(1, 240 // base)                   # total blocks stay <= ~240
    target = max(1, min(by_depth, by_band))
    sk = 1
    while sk * 2 <= target:
        sk *= 2
    return sk


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    tile_m, tile_n, tile_k, threads, swizzle = _pick_tile(m, n)
    base_blocks = ((m + tile_m - 1) // tile_m) * ((n + tile_n - 1) // tile_n)
    split_k = _split_k_factor(m, n, k, tile_m, tile_n, tile_k)

    # Under-filled narrow/deep-K regime with fully divisible geometry -> two-stage split-K.
    use_splitk = (
        split_k >= 2
        and base_blocks <= 40
        and k >= 512
        and m % tile_m == 0
        and n % tile_n == 0
        and k % (tile_k * split_k) == 0
    )

    if use_splitk:
        k_chunk = k // split_k

        @T.prim_func
        def gemm_splitk(
            A: T.Tensor((m, k), "float16"),
            B: T.Tensor((k, n), "float16"),
            P: T.Tensor((split_k, m, n), "float32"),
        ):
            with T.Kernel(n // tile_n, m // tile_m, split_k, threads=threads) as (bn, bm, sk):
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
                for bk in T.serial(k_chunk // tile_k):
                    T.copy(A[bm * tile_m, sk * k_chunk + bk * tile_k], left)
                    T.copy(B[sk * k_chunk + bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                T.copy(acc, P[sk, bm * tile_m, bn * tile_n])

        @T.prim_func
        def splitk_reduce(
            P: T.Tensor((split_k, m, n), "float32"),
            C: T.Tensor((m, n), "float16"),
        ):
            with T.Kernel(n // 16, m // tile_m, threads=threads) as (bn, bm):
                part = T.alloc_fragment((split_k, tile_m, 16), "float32")
                summed = T.alloc_fragment((tile_m, 16), "float32")
                T.copy(P[:, bm * tile_m:(bm + 1) * tile_m, bn * 16:(bn + 1) * 16], part)
                T.reduce_sum(part, summed, dim=0)
                for i, j in T.Parallel(tile_m, 16):
                    C[bm * tile_m + i, bn * 16 + j] = T.Cast("float16", summed[i, j])

        stage1 = tilelang.compile(gemm_splitk, target={"kind": "hcu", "mcpu": arch})
        stage2 = tilelang.compile(splitk_reduce, target={"kind": "hcu", "mcpu": arch})

        def kernel(A, B, C):
            P = torch.empty((split_k, m, n), dtype=torch.float32, device=A.device)
            stage1(A, B, P)
            stage2(P, C)
            return C

        return kernel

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

    # Guarded path for non-divisible M/N/K (including K % 32 != 0):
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
