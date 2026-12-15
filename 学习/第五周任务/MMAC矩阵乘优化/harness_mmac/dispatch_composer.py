"""Per-shape best MMAC dispatch auto-composer.

Generates clean, non-hardcoded TileLang-Hygon source combining the best
measured mid-range config and large-range config via generic CU block-count
dispatch, preserving K%tile_k!=0 tail guards and _GFX936_FP16_MMAC macro.
"""
from __future__ import annotations

from typing import Any, Mapping

from resource_estimator import estimate_mmac_resources


VALID_WARP_POLICIES = {"Square", "FullRow", "FullCol"}


def _validate_cfg(cfg: Mapping[str, Any], label: str) -> dict[str, Any]:
    required = ("tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle")
    for key in required:
        if key not in cfg:
            raise ValueError(f"{label} missing key {key!r}")
    panel_size = int(cfg.get("panel_size", 0))
    if panel_size < 0 or panel_size > 32:
        raise ValueError(f"{label} panel_size={panel_size} must be in [0, 32]")
    warp_policy = str(cfg.get("warp_policy", "Square"))
    if warp_policy not in VALID_WARP_POLICIES:
        raise ValueError(f"{label} warp_policy={warp_policy!r} not in {sorted(VALID_WARP_POLICIES)}")
    k_pack = int(cfg.get("k_pack", 1))
    if k_pack not in (1, 2):
        raise ValueError(f"{label} k_pack={k_pack} must be 1 or 2")
    vec_epilogue = bool(cfg.get("vec_epilogue", False))

    norm = {
        "tile_m": int(cfg["tile_m"]),
        "tile_n": int(cfg["tile_n"]),
        "tile_k": int(cfg["tile_k"]),
        "threads": int(cfg["threads"]),
        "num_stages": int(cfg["num_stages"]),
        "swizzle": bool(cfg["swizzle"]),
        "panel_size": panel_size,
        "warp_policy": warp_policy,
        "k_pack": k_pack,
        "vec_epilogue": vec_epilogue,
    }
    est = estimate_mmac_resources(
        m=2048, k=2048, n=2048,
        tile_m=norm["tile_m"], tile_n=norm["tile_n"], tile_k=norm["tile_k"],
        threads=norm["threads"], num_stages=norm["num_stages"],
    )
    if not est["feasible"]:
        raise ValueError(f"{label} config infeasible on BW1000: {est['warnings']}")
    return norm


def _emit_mmac_branch(fn_name: str, cfg: dict[str, Any]) -> str:
    tm, tn, tk = cfg["tile_m"], cfg["tile_n"], cfg["tile_k"]
    th, st, sw = cfg["threads"], cfg["num_stages"], cfg["swizzle"]
    ps, wp, kp, ve = cfg["panel_size"], cfg["warp_policy"], cfg["k_pack"], cfg["vec_epilogue"]

    swizzle_cta_line = f"                T.use_swizzle(panel_size={ps})\n" if ps > 0 else ""
    lds_swizzle_block = (
        "                T.annotate_layout({\n"
        "                    left: tilelang.layout.make_swizzled_layout(left),\n"
        "                    right: tilelang.layout.make_swizzled_layout(right),\n"
        "                })\n"
        if sw
        else ""
    )
    loop_hdr = (
        f"for bk in T.Pipelined(k // {tk}, num_stages={st}):"
        if st >= 2
        else f"for bk in T.serial(k // {tk}):"
    )
    gemm_call = f"T.gemm(left, right, acc, policy=T.GemmWarpPolicy.{wp}, k_pack={kp})"
    epilogue_block = (
        f"                T.copy(acc, C[bm * {tm}, bn * {tn}])\n"
        if ve
        else (
            f"                for i, j in T.Parallel({tm}, {tn}):\n"
            f"                    C[bm * {tm} + i, bn * {tn} + j] = T.Cast(\"float16\", acc[i, j])\n"
        )
    )

    return f'''def {fn_name}(m, k, n, arch):
    all_div = (m % {tm} == 0) and (n % {tn} == 0) and (k % {tk} == 0)
    if all_div:
        @T.prim_func
        def gemm_fast(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // {tn}, m // {tm}, threads={th}) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
{swizzle_cta_line}                left = T.alloc_shared(({tm}, {tk}), "float16")
                right = T.alloc_shared(({tk}, {tn}), "float16")
                acc = T.alloc_fragment(({tm}, {tn}), "float32")
{lds_swizzle_block}                T.clear(acc)
                {loop_hdr}
                    T.copy(A[bm * {tm}, bk * {tk}], left)
                    T.copy(B[bk * {tk}, bn * {tn}], right)
                    {gemm_call}
{epilogue_block}        return tilelang.compile(gemm_fast, target={{"kind": "hcu", "mcpu": arch}})

    mn_div = (m % {tm} == 0) and (n % {tn} == 0)
    if mn_div and k >= {tk}:
        k_full = k // {tk}
        k_rem_base = k_full * {tk}
        @T.prim_func
        def gemm_k_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // {tn}, m // {tm}, threads={th}) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
{swizzle_cta_line}                left = T.alloc_shared(({tm}, {tk}), "float16")
                right = T.alloc_shared(({tk}, {tn}), "float16")
                acc = T.alloc_fragment(({tm}, {tn}), "float32")
{lds_swizzle_block}                T.clear(acc)
                for bk in T.serial(k_full):
                    T.copy(A[bm * {tm}, bk * {tk}], left)
                    T.copy(B[bk * {tk}, bn * {tn}], right)
                    {gemm_call}
                for i, kk in T.Parallel({tm}, {tk}):
                    gk = k_rem_base + kk
                    left[i, kk] = T.if_then_else(gk < k, A[bm * {tm} + i, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel({tk}, {tn}):
                    gk = k_rem_base + kk
                    right[kk, j] = T.if_then_else(gk < k, B[gk, bn * {tn} + j], T.Cast("float16", 0.0))
                {gemm_call}
{epilogue_block}        return tilelang.compile(gemm_k_tail, target={{"kind": "hcu", "mcpu": arch}})

    @T.prim_func
    def gemm_tail(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(n, {tn}), T.ceildiv(m, {tm}), threads={th}) as (bn, bm):
            T.import_source(_GFX936_FP16_MMAC)
            left = T.alloc_shared(({tm}, {tk}), "float16")
            right = T.alloc_shared(({tk}, {tn}), "float16")
            acc = T.alloc_fragment(({tm}, {tn}), "float32")
            T.clear(acc)
            for bk in T.serial(T.ceildiv(k, {tk})):
                for i, kk in T.Parallel({tm}, {tk}):
                    gm = bm * {tm} + i
                    gk = bk * {tk} + kk
                    left[i, kk] = T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))
                for kk, j in T.Parallel({tk}, {tn}):
                    gk = bk * {tk} + kk
                    gn = bn * {tn} + j
                    right[kk, j] = T.if_then_else(gk < k and gn < n, B[gk, gn], T.Cast("float16", 0.0))
                T.gemm(left, right, acc)
            for i, j in T.Parallel({tm}, {tn}):
                gm = bm * {tm} + i
                gn = bn * {tn} + j
                if gm < m and gn < n:
                    C[gm, gn] = T.Cast("float16", acc[i, j])

    return tilelang.compile(gemm_tail, target={{"kind": "hcu", "mcpu": arch}})
'''


def compose_mmac_source(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    small_cfg: Mapping[str, Any] | None = None,
    cu_threshold_blocks_128: int = 80,
) -> str:
    """Compose a single build(m, k, n) module dispatching across small/mid/large regimes."""
    mid = _validate_cfg(mid_cfg, "mid_cfg")
    large = _validate_cfg(large_cfg, "large_cfg")
    small = _validate_cfg(
        small_cfg
        or {
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 32,
            "threads": 128,
            "num_stages": 1,
            "swizzle": False,
            "panel_size": 0,
            "warp_policy": "Square",
            "k_pack": 1,
            "vec_epilogue": mid["vec_epilogue"],
        },
        "small_cfg",
    )
    if not isinstance(cu_threshold_blocks_128, int) or cu_threshold_blocks_128 <= 0:
        raise ValueError("cu_threshold_blocks_128 must be a positive integer")

    small_fn = _emit_mmac_branch("_build_small", small)
    mid_fn = _emit_mmac_branch("_build_mid", mid)
    large_fn = _emit_mmac_branch("_build_large", large)

    return f'''"""Auto-composed BW1000 FP16->FP32->FP16 MMAC kernel (3-regime per-shape dispatch).

Small/narrow: {small["tile_m"]}x{small["tile_n"]}x{small["tile_k"]}, threads={small["threads"]}, stages={small["num_stages"]}, swizzle={small["swizzle"]}
Mid-range: {mid["tile_m"]}x{mid["tile_n"]}x{mid["tile_k"]}, threads={mid["threads"]}, stages={mid["num_stages"]}, swizzle={mid["swizzle"]}, panel={mid["panel_size"]}, policy={mid["warp_policy"]}, k_pack={mid["k_pack"]}, vec_epi={mid["vec_epilogue"]}
Large-range (blocks_128 >= {cu_threshold_blocks_128}): {large["tile_m"]}x{large["tile_n"]}x{large["tile_k"]}, threads={large["threads"]}, stages={large["num_stages"]}, swizzle={large["swizzle"]}, panel={large["panel_size"]}, policy={large["warp_policy"]}, k_pack={large["k_pack"]}, vec_epi={large["vec_epilogue"]}
"""
import torch
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""


{small_fn}

{mid_fn}

{large_fn}

_MID_TILE_M = {mid["tile_m"]}
_MID_TILE_N = {mid["tile_n"]}
_LARGE_TILE_M = {large["tile_m"]}
_LARGE_TILE_N = {large["tile_n"]}
_CU_THRESHOLD = {cu_threshold_blocks_128}


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    blocks_mid = ((m + _MID_TILE_M - 1) // _MID_TILE_M) * ((n + _MID_TILE_N - 1) // _MID_TILE_N)
    if blocks_128 >= _CU_THRESHOLD and m >= _LARGE_TILE_M and n >= _LARGE_TILE_N:
        return _build_large(m, k, n, arch)
    if m < _MID_TILE_M or n < _MID_TILE_N or blocks_mid < (_CU_THRESHOLD // 4):
        return _build_small(m, k, n, arch)
    return _build_mid(m, k, n, arch)
'''


def compose_hybrid_mmac_source(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    small_cfg: Mapping[str, Any] | None = None,
    hip_large_cfg: Mapping[str, Any] | None = None,
    hip_wide_cfg: Mapping[str, Any] | None = None,
    cu_threshold_blocks_128: int = 80,
) -> str:
    """Compose a hybrid TileLang + Native HIP-Direct MMAC module.

    Routes large aligned compute-heavy 2D grids (grid_m >= 2, grid_n >= 2, blocks >= CU)
    and large 1D wide streaming grids (grid_m == 1, blocks_128 >= CU) to zero-conflict
    native HIP-Direct v_mmac kernels (100% ds_read_b64 + 100% global_store_dwordx4,
    VGPR <= 120), while preserving TileLang's swizzled 64x64 / fast K-tail path for
    small, medium, narrow, and non-divisible shapes.
    """
    import sys
    from pathlib import Path

    week5_root = Path(__file__).resolve().parents[2]
    if str(week5_root) not in sys.path:
        sys.path.insert(0, str(week5_root))
    from opt_engine.hip_direct_backend import generate_hip_mmac_source, validate_hip_mmac_cfg

    mid = _validate_cfg(mid_cfg, "mid_cfg")
    large = _validate_cfg(large_cfg, "large_cfg")
    small = _validate_cfg(
        small_cfg
        or {
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 32,
            "threads": 128,
            "num_stages": 1,
            "swizzle": True,
            "panel_size": 0,
            "warp_policy": "Square",
            "k_pack": 1,
            "vec_epilogue": False,
        },
        "small_cfg",
    )
    h_large = validate_hip_mmac_cfg(
        hip_large_cfg
        or {
            "tile_m": 128,
            "tile_n": 256,
            "tile_k": 32,
            "warps_m": 2,
            "warps_n": 4,
            "panel_size": 8,
            "reg_prefetch": False,
        },
        "hip_large_cfg",
    )
    h_wide = validate_hip_mmac_cfg(
        hip_wide_cfg
        or {
            "tile_m": 128,
            "tile_n": 128,
            "tile_k": 32,
            "warps_m": 2,
            "warps_n": 2,
            "panel_size": 0,
            "reg_prefetch": True,
        },
        "hip_wide_cfg",
    )
    hip_src = generate_hip_mmac_source(
        mid_cfg=h_wide,
        large_cfg=h_large,
        wide_cfg=h_wide,
        cu_threshold_blocks_128=cu_threshold_blocks_128,
    )

    small_fn = _emit_mmac_branch("_build_small", small)
    mid_fn = _emit_mmac_branch("_build_mid", mid)
    large_fn = _emit_mmac_branch("_build_large", large)

    return f'''"""Auto-composed Hybrid Dual-Backend BW1000 FP16->FP32->FP16 MMAC kernel.

- Large 2D aligned (grid_m>=2, grid_n>=2, blocks>={cu_threshold_blocks_128}):
  HIP-Direct {h_large["tile_m"]}x{h_large["tile_n"]}x{h_large["tile_k"]} (w{h_large["warps_m"]}x{h_large["warps_n"]}, pf={h_large["reg_prefetch"]}, panel={h_large["panel_size"]})
- Large 1D wide streaming (grid_m==1, blocks_128>={cu_threshold_blocks_128}):
  HIP-Direct {h_wide["tile_m"]}x{h_wide["tile_n"]}x{h_wide["tile_k"]} (w{h_wide["warps_m"]}x{h_wide["warps_n"]}, pf={h_wide["reg_prefetch"]}, panel={h_wide["panel_size"]})
- Small / Mid / Narrow / Odd-K:
  TileLang swizzled small={small["tile_m"]}x{small["tile_n"]}x{small["tile_k"]}, mid={mid["tile_m"]}x{mid["tile_n"]}x{mid["tile_k"]}, fallback_large={large["tile_m"]}x{large["tile_n"]}x{large["tile_k"]}
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline
import tilelang
import tilelang.language as T

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""

HIP_SOURCE = {hip_src!r}

_HIP_CACHE = {{}}


def _get_hip_fn(arch):
    if arch in _HIP_CACHE:
        return _HIP_CACHE[arch]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    h = hashlib.sha256(f"{{arch}}:{{HIP_SOURCE}}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_hybrid_{{h}}"
    cache_root = os.environ.get("HLK_HIP_CACHE_DIR")
    bdir_str = None
    if cache_root:
        bdir = Path(cache_root) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=HIP_SOURCE,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={{arch}}"],
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_mmac_gemm_fp16
    _HIP_CACHE[arch] = fn
    return fn


{small_fn}

{mid_fn}

{large_fn}

_MID_TILE_M = {mid["tile_m"]}
_MID_TILE_N = {mid["tile_n"]}
_LARGE_TILE_M = {large["tile_m"]}
_LARGE_TILE_N = {large["tile_n"]}
_HIP_L_TM = {h_large["tile_m"]}
_HIP_L_TN = {h_large["tile_n"]}
_HIP_L_TK = {h_large["tile_k"]}
_HIP_W_TM = {h_wide["tile_m"]}
_HIP_W_TN = {h_wide["tile_n"]}
_HIP_W_TK = {h_wide["tile_k"]}
_CU_THRESHOLD = {cu_threshold_blocks_128}


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    # Route 1: Large aligned 2D compute-heavy matrices -> HIP-Direct 128x256x32
    if (m % _HIP_L_TM == 0) and (n % _HIP_L_TN == 0) and (k % _HIP_L_TK == 0):
        gm_h = m // _HIP_L_TM
        gn_h = n // _HIP_L_TN
        if gm_h >= 2 and gn_h >= 2 and (gm_h * gn_h) >= _CU_THRESHOLD:
            return _get_hip_fn(arch)

    # Route 2: Large aligned 1D wide streaming matrices -> HIP-Direct 128x128x32 (REG_PF)
    if (m % _HIP_W_TM == 0) and (n % _HIP_W_TN == 0) and (k % _HIP_W_TK == 0):
        gm_w = m // _HIP_W_TM
        gn_w = n // _HIP_W_TN
        if gm_w == 1 and gn_w >= _CU_THRESHOLD:
            return _get_hip_fn(arch)

    # Route 3: Small / Mid / Narrow / Odd-K -> TileLang swizzled + fast K-tail
    blocks_128 = ((m + 127) // 128) * ((n + 127) // 128)
    blocks_mid = ((m + _MID_TILE_M - 1) // _MID_TILE_M) * ((n + _MID_TILE_N - 1) // _MID_TILE_N)
    if blocks_128 >= _CU_THRESHOLD and m >= _LARGE_TILE_M and n >= _LARGE_TILE_N:
        return _build_large(m, k, n, arch)
    if m < _MID_TILE_M or n < _MID_TILE_N or blocks_mid < (_CU_THRESHOLD // 4):
        return _build_small(m, k, n, arch)
    return _build_mid(m, k, n, arch)
'''
