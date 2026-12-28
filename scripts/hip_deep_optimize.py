"""Deep BW1000 (gfx936) multi-shape native HIP sweep, official evaluation, and holdout verification.

SAFETY & ISOLATION INVARIANTS:
- Strictly enforces Cards 4-7 ONLY via `validate_compute_card_selection` (Cards 0-3 raise PermissionError).
- Never modifies `/srv/shaowenjie-storage/hlk` or any frozen G0 archive.
- Reports `vs G0`, `vs PyTorch FP32 reference`, and `vs FP16 library` (diagnostic) as separate columns.
- Zero shape-specific `==` cheating: winners bind strictly to geometric regimes in
  `configs/hip_multishape_regimes_v1.json` and are tested zero-tuning on `paired_agent_holdout_v1.json`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimization.candidates import STORE, CandidateStore
from optimization.hip_compiler import DTKHipccBackend
from optimization.hip_gfx936_library import (
    GeneratedHIPKernel,
    make_add_relu_hip,
    make_layernorm_hip,
    make_mmac_gemm_hip,
    make_mmac_gemm_kmaj_hip,
    make_mmac_gemm_kmaj_f16_hip,
    make_mmac_gemm_v2_hip,
    make_reduce_sum_hip,
    make_residual_rmsnorm_hip,
    make_rmsnorm_hip,
    make_silu_hip,
    make_softmax_hip,
    make_swiglu_hip,
)
from optimization.hip_isa_pmc import analyze_gfx936_assembly, build_parent_candidate_diff
from optimization.hip_live_runner import (
    LiveBW1000EvaluatorBackend,
    _extract_timing_metrics,
    admit_bw1000_compute_card,
    resolve_numa_local_cpu,
    validate_compute_card_selection,
)
from optimization.hip_multishape import (
    HIPRegimeVariant,
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
    resolve_launch_calls,
)
from optimization.hip_seed_extractor import (
    build_task_abi_contract,
    initialize_portfolio_from_frozen_g0,
)
from optimization.hip_verifier import preflight_hip_variant
from optimization.hip_compiler import prepare_launch_or_fallback
from optimization.shape_gates import assess_windows
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.device_package import LaunchGraph, checked_graph, prepare_launch
from runner.task_registry import get_task_adapter


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _geomean(vals: Sequence[float]) -> float | None:
    pos = [float(v) for v in vals if v is not None and float(v) > 0.0 and math.isfinite(float(v))]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def candidate_grid(
    task_key: str,
    regime_id: str,
    kernel_gen: str = "v2",
    *,
    enable_extended_catalog: bool = False,
) -> list[GeneratedHIPKernel]:
    """Structured single-axis BW1000 gfx936 candidate grids per operator family."""
    if task_key in ("add_relu_fp16_v1", "silu_fp16_dev_v1", "swiglu_fp16_v1"):
        factory = {
            "add_relu_fp16_v1": make_add_relu_hip,
            "silu_fp16_dev_v1": make_silu_hip,
            "swiglu_fp16_v1": make_swiglu_hip,
        }[task_key]
        prefix = {"add_relu_fp16_v1": "ar", "silu_fp16_dev_v1": "sl", "swiglu_fp16_v1": "sg"}[task_key]
        specs = [
            (64, 8, 1),
            (128, 8, 1),
            (256, 8, 1),
            (256, 8, 2),
            (256, 8, 4),
            (512, 8, 1),
            (512, 8, 2),
            (1024, 8, 1),
            (256, 1, 1),
        ]
        return [
            factory(symbol=f"{prefix}_{regime_id}_c{idx}", block_threads=bt, vec_width=vec, items_per_thread=ipt)
            for idx, (bt, vec, ipt) in enumerate(specs)
        ]

    if task_key in ("softmax_v1", "rmsnorm_v1", "residual_rmsnorm_v1"):
        factory = {
            "softmax_v1": make_softmax_hip,
            "rmsnorm_v1": make_rmsnorm_hip,
            "residual_rmsnorm_v1": make_residual_rmsnorm_hip,
        }[task_key]
        prefix = {"softmax_v1": "sm", "rmsnorm_v1": "rn", "residual_rmsnorm_v1": "rrn"}[task_key]
        specs = [
            (64, 1, 8, "half_regs"),
            (64, 2, 8, "half_regs"),
            (64, 4, 8, "half_regs"),
            (64, 8, 8, "half_regs"),
            (128, 1, 8, "half_regs"),
            (256, 1, 8, "half_regs"),
            (512, 1, 8, "half_regs"),
            (1024, 1, 8, "half_regs"),
            (64, 4, 8, "two_pass"),
            (256, 1, 8, "two_pass"),
        ]
        return [
            factory(symbol=f"{prefix}_{regime_id}_c{idx}", threads_per_row=tpr, rows_per_block=rpb, vec_width=vec, cache_mode=cm)  # type: ignore[arg-type]
            for idx, (tpr, rpb, vec, cm) in enumerate(specs)
        ]

    if task_key == "reduce_sum_v1":
        specs = [
            (64, 1, 8, "kahan_f32"),
            (64, 2, 8, "kahan_f32"),
            (64, 4, 8, "kahan_f32"),
            (64, 8, 8, "kahan_f32"),
            (128, 1, 8, "kahan_f32"),
            (256, 1, 8, "kahan_f32"),
            (512, 1, 8, "kahan_f32"),
            (64, 1, 8, "fp64"),
            (64, 4, 8, "fp64"),
            (128, 1, 8, "fp64"),
            (256, 1, 8, "fp64"),
            (512, 1, 8, "fp64"),
            (1024, 1, 8, "fp64"),
            (64, 2, 8, "fp32"),
            (128, 1, 8, "fp32"),
            (256, 1, 8, "fp32"),
        ]
        out: list[GeneratedHIPKernel] = []
        for idx, (tpr, rpb, vec, acc) in enumerate(specs):
            if rpb > 1 and tpr != 64:
                continue
            out.append(
                make_reduce_sum_hip(
                    symbol=f"rs_{regime_id}_c{idx}",
                    threads_per_row=tpr,
                    rows_per_block=rpb,
                    vec_width=vec,
                    accum_mode=acc,  # type: ignore[arg-type]
                )
            )
        return out

    if task_key == "layernorm_compat_v1":
        specs = [
            (64, 1, 8, "half_regs"),
            (64, 2, 8, "half_regs"),
            (64, 4, 8, "half_regs"),
            (64, 8, 8, "half_regs"),
            (128, 1, 8, "half_regs"),
            (256, 1, 8, "half_regs"),
            (512, 1, 8, "half_regs"),
            (1024, 1, 8, "half_regs"),
            (128, 1, 8, "lds"),
            (256, 1, 8, "lds"),
            (512, 1, 8, "lds"),
            (256, 1, 8, "two_pass"),
        ]
        out = []
        for idx, (tpr, rpb, vec, cache) in enumerate(specs):
            if rpb > 1 and (tpr != 64 or cache == "lds"):
                continue
            out.append(
                make_layernorm_hip(
                    symbol=f"ln_{regime_id}_c{idx}",
                    threads_per_row=tpr,
                    rows_per_block=rpb,
                    vec_width=vec,
                    cache_mode=cache,  # type: ignore[arg-type]
                )
            )
        return out

    if task_key in ("matmul_v1", "matmul_bias_silu_v1"):
        epi = "bias_silu_dual_round" if task_key == "matmul_bias_silu_v1" else "plain"
        if enable_extended_catalog:
            v2_candidates = candidate_grid(task_key, regime_id, kernel_gen="v2")
            kmaj_candidates = candidate_grid(task_key, regime_id, kernel_gen="v3")
            ext = v2_candidates + [gk for gk in kmaj_candidates if int(gk.knobs.get("split_k", 1)) == 1]
            if task_key == "matmul_v1":
                f16_specs = [
                    (32, "reg_prefetch", 1),
                    (32, "reg_prefetch", 2),
                    (32, "reg_prefetch", 3),
                    (32, "reg_prefetch", 4),
                    (32, "reg_prefetch", 5),
                    (64, "sync", 1),
                    (64, "sync", 2),
                    (64, "sync", 3),
                    (64, "sync", 4),
                    (64, "sync", 5),
                ]
                for idx, (bk, pipe, split_k) in enumerate(f16_specs):
                    try:
                        ext.append(make_mmac_gemm_kmaj_f16_hip(
                            symbol=f"mm4_{regime_id}_c{idx}",
                            bm=128,
                            bn=128,
                            bk=bk,
                            wm=2,
                            wn=2,
                            pipeline=pipe,  # type: ignore[arg-type]
                            group_m=8,
                            split_k=split_k,
                        ))
                    except ValueError:
                        continue
            return ext
        if kernel_gen == "v3":
            # K-major Half-LDS exact-promote FP32 MMAC with deterministic Split-K
            # (zero LDS pad, 0 bank conflicts, 16B A/B loads, 2x smaller LDS vs v2 f32_mmac!)
            kmaj_specs = [
                # (bm, bn, bk, wm, wn, pipeline, kk_dbuf, group_m, split_k)
                (64, 64, 32, 2, 2, "reg_prefetch", True, 8, 1),
                (64, 64, 32, 2, 2, "reg_prefetch", True, 8, 2),
                (64, 64, 32, 2, 2, "reg_double_buffer", True, 8, 1),
                (64, 64, 32, 2, 2, "reg_double_buffer", True, 8, 2),
                (64, 64, 32, 4, 4, "reg_prefetch", True, 8, 1),
                (64, 128, 32, 2, 2, "reg_prefetch", True, 8, 1),
                (64, 128, 32, 2, 2, "reg_prefetch", True, 8, 2),
                (64, 128, 32, 2, 2, "reg_prefetch", True, 8, 4),
                (64, 128, 32, 2, 4, "reg_prefetch", True, 8, 1),
                (64, 128, 32, 2, 4, "reg_prefetch", True, 8, 2),
                (64, 128, 32, 2, 4, "reg_double_buffer", True, 8, 1),
                (64, 128, 32, 4, 4, "reg_prefetch", True, 8, 1),
                (128, 64, 32, 2, 2, "reg_prefetch", True, 8, 1),
                (128, 64, 32, 2, 2, "reg_prefetch", True, 8, 2),
                (128, 64, 32, 2, 2, "reg_prefetch", True, 8, 4),
                (128, 64, 32, 4, 2, "reg_prefetch", True, 8, 1),
                (128, 64, 32, 4, 2, "reg_prefetch", True, 8, 2),
                (128, 64, 32, 4, 4, "reg_prefetch", True, 8, 1),
                (128, 128, 32, 2, 2, "reg_prefetch", False, 8, 1),
                (128, 128, 32, 2, 2, "reg_prefetch", True, 8, 1),
                (128, 128, 32, 2, 2, "reg_prefetch", True, 8, 2),
                (128, 128, 32, 2, 2, "reg_prefetch", True, 8, 3),
                (128, 128, 32, 2, 2, "reg_prefetch", True, 8, 4),
                (128, 128, 32, 2, 2, "reg_prefetch", True, 8, 5),
                (128, 128, 32, 2, 2, "reg_double_buffer", True, 8, 3),
                (128, 128, 32, 2, 2, "reg_double_buffer", True, 8, 5),
                (128, 128, 16, 2, 2, "reg_prefetch", True, 8, 3),
                (128, 128, 16, 2, 2, "reg_double_buffer", True, 8, 5),
            ]
            out = []
            for idx, (bm, bn, bk, wm, wn, pipe, kkdb, gm, sk) in enumerate(kmaj_specs):
                if regime_id == "small_decode" and (max(bm, bn) > 64 or sk > 1):
                    continue
                if regime_id == "irregular_tail" and sk > 2:
                    continue
                if regime_id in ("medium_cu_fill", "large_square") and sk > 2:
                    continue
                try:
                    out.append(
                        make_mmac_gemm_kmaj_hip(
                            symbol=f"mm3_{regime_id}_c{idx}",
                            bm=bm,
                            bn=bn,
                            bk=bk,
                            wm=wm,
                            wn=wn,
                            pipeline=pipe,  # type: ignore[arg-type]
                            kk_dbuf=kkdb,
                            group_m=gm,
                            split_k=sk,
                            fused_epilogue=epi,  # type: ignore[arg-type]
                        )
                    )
                except ValueError:
                    continue
            return out

        if kernel_gen == "v2":
            # (prec, bm, bn, bk, wm, wn, pad_a, pad_b, b_layout, pipeline, group_m)
            # pad=4 for f16 transposed_vec4 & pad=2 for f32 transposed_vec2 -> 100% bank-conflict-free ds_read_b64!
            # pad=8 for f16 row_major -> 16-byte aligned ds_write_b128!
            v2_specs = [
                # Small & medium low-wave tiles (S01/S02/M01/M03/L01)
                ("f16_mmac", 32, 32, 32, 1, 2, 4, 4, "transposed_vec4", "sync", 1),
                ("f16_mmac", 32, 32, 32, 1, 2, 4, 4, "transposed_vec4", "reg_prefetch", 1),
                ("f16_mmac", 32, 32, 32, 1, 2, 8, 8, "row_major", "sync", 1),
                ("f16_mmac", 32, 64, 32, 1, 2, 4, 4, "transposed_vec4", "sync", 4),
                ("f16_mmac", 32, 64, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 32, 64, 32, 2, 2, 4, 4, "transposed_vec4", "double_buffer", 4),
                ("f16_mmac", 32, 64, 32, 2, 2, 8, 8, "row_major", "reg_prefetch", 4),
                ("f16_mmac", 32, 128, 32, 2, 4, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 32, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 32, 32, 2, 2, 8, 8, "row_major", "reg_prefetch", 4),
                # Core 64x64 family (256 blocks on L03 = 3.2 waves on 80 CUs!)
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "sync", 4),
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "double_buffer", 4),
                ("f16_mmac", 64, 64, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "sync", 4),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "reg_prefetch", 4),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "double_buffer", 4),
                ("f16_mmac", 64, 64, 64, 2, 2, 4, 4, "transposed_vec4", "sync", 4),
                ("f16_mmac", 64, 64, 64, 2, 2, 8, 8, "row_major", "sync", 4),
                ("f16_mmac", 64, 64, 32, 1, 4, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                # 64x128 & 128x64 high-reuse tiles
                ("f16_mmac", 64, 128, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 64, 128, 32, 2, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 64, 128, 32, 2, 4, 4, 4, "transposed_vec4", "double_buffer", 8),
                ("f16_mmac", 64, 128, 32, 2, 4, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 64, 128, 32, 2, 4, 8, 8, "row_major", "double_buffer", 8),
                ("f16_mmac", 128, 64, 32, 2, 2, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 64, 32, 4, 2, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 64, 32, 4, 2, 4, 4, "transposed_vec4", "double_buffer", 8),
                ("f16_mmac", 128, 64, 32, 4, 2, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 128, 64, 32, 4, 2, 8, 8, "row_major", "double_buffer", 8),
                # 128x128 large-arithmetic-intensity tiles (L02/L04/M04)
                ("f16_mmac", 128, 128, 32, 2, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 128, 32, 4, 2, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 128, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 128, 32, 4, 4, 4, 4, "transposed_vec4", "double_buffer", 8),
                ("f16_mmac", 128, 128, 32, 2, 2, 4, 4, "transposed_vec4", "double_buffer", 8),
                ("f16_mmac", 128, 128, 32, 4, 2, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 128, 128, 32, 4, 4, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 128, 128, 32, 4, 4, 8, 8, "row_major", "double_buffer", 8),
                ("f16_mmac", 128, 128, 64, 4, 4, 4, 4, "transposed_vec4", "sync", 8),
                # High-wave TM=1/TN=1 silicon breakthrough tiles (M04: 2.54x PT / 1.17x Lib!)
                ("f16_mmac", 32, 64, 32, 2, 4, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 32, 32, 4, 2, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 64, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 64, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 64, 64, 32, 4, 4, 4, 4, "transposed_vec4", "double_buffer", 8),
                ("f16_mmac", 64, 64, 32, 4, 4, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 64, 64, 64, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 4),
                ("f16_mmac", 64, 64, 64, 4, 4, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, "row_major", "reg_prefetch", 8),
                ("f16_mmac", 64, 128, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                ("f16_mmac", 128, 64, 32, 4, 4, 4, 4, "transposed_vec4", "reg_prefetch", 8),
                # Strict FP32-MMAC fallbacks (exact FP16->FP32 inputs for dual-rounding safety!)
                ("f32_mmac", 32, 64, 16, 2, 2, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 32, 64, 16, 2, 4, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 64, 64, 16, 2, 2, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 64, 64, 16, 2, 2, 2, 2, "transposed_vec2", "double_buffer", 4),
                ("f32_mmac", 64, 64, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 64, 64, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 64, 32, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 64, 32, 4, 4, 2, 2, "transposed_vec2", "double_buffer", 8),
                ("f32_mmac", 64, 64, 64, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 32, 64, 32, 2, 4, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 64, 32, 32, 4, 2, 2, 2, "transposed_vec2", "reg_prefetch", 4),
                ("f32_mmac", 64, 128, 16, 2, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 128, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 128, 32, 2, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 128, 32, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 64, 128, 32, 4, 4, 2, 2, "transposed_vec2", "double_buffer", 8),
                ("f32_mmac", 128, 64, 16, 4, 2, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 64, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 64, 32, 4, 2, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 64, 32, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 64, 32, 4, 4, 2, 2, "transposed_vec2", "double_buffer", 8),
                ("f32_mmac", 128, 128, 16, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 128, 32, 4, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 128, 32, 4, 4, 2, 2, "transposed_vec2", "sync", 8),
                ("f32_mmac", 128, 128, 32, 2, 4, 2, 2, "transposed_vec2", "reg_prefetch", 8),
                ("f32_mmac", 128, 128, 32, 4, 2, 2, 2, "transposed_vec2", "reg_prefetch", 8),
            ]
            out = []
            for idx, (prec, bm, bn, bk, wm, wn, pa, pb, bl, pipe, gm) in enumerate(v2_specs):
                if regime_id == "small_decode" and max(bm, bn) > 64:
                    continue
                if regime_id == "small_decode" and bk > 32:
                    continue
                try:
                    out.append(
                        make_mmac_gemm_v2_hip(
                            symbol=f"mm2_{regime_id}_c{idx}",
                            precision=prec,  # type: ignore[arg-type]
                            bm=bm,
                            bn=bn,
                            bk=bk,
                            wm=wm,
                            wn=wn,
                            pad_a=pa,
                            pad_b=pb,
                            b_layout=bl,  # type: ignore[arg-type]
                            pipeline=pipe,  # type: ignore[arg-type]
                            group_m=gm,
                            fused_epilogue=epi,  # type: ignore[arg-type]
                        )
                    )
                except ValueError:
                    continue
            return out

        # v1 fallback menu (retained for reproducible A/B comparison)
        # (prec, bm, bn, bk, wm, wn, pad_a, pad_b, b_transposed, double_buffer, group_m)
        mmac_specs = [
            ("f16_mmac", 32, 32, 16, 1, 1, 8, 8, True, False, 1),
            ("f16_mmac", 32, 32, 32, 1, 2, 8, 8, True, False, 1),
            ("f16_mmac", 32, 64, 32, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 64, 32, 32, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 64, 64, 16, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, False, False, 4),
            ("f16_mmac", 64, 64, 32, 2, 2, 0, 0, True, False, 4),
            ("f16_mmac", 64, 64, 32, 2, 2, 8, 8, True, True, 4),
            ("f16_mmac", 64, 128, 16, 2, 4, 8, 8, True, False, 4),
            ("f16_mmac", 64, 128, 32, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 64, 128, 32, 2, 4, 8, 8, True, False, 8),
            ("f16_mmac", 64, 128, 32, 2, 2, 8, 8, True, True, 8),
            ("f16_mmac", 128, 64, 16, 4, 2, 8, 8, True, False, 4),
            ("f16_mmac", 128, 64, 32, 2, 2, 8, 8, True, False, 4),
            ("f16_mmac", 128, 64, 32, 4, 2, 8, 8, True, False, 8),
            ("f16_mmac", 128, 64, 32, 2, 2, 8, 8, True, True, 8),
            ("f16_mmac", 128, 128, 16, 2, 4, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 16, 4, 2, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 16, 4, 4, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 16, 2, 2, 8, 8, True, True, 8),
            ("f16_mmac", 128, 128, 32, 2, 4, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 32, 4, 2, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 32, 4, 4, 8, 8, True, False, 8),
            ("f16_mmac", 128, 128, 32, 2, 2, 8, 8, True, True, 8),
            ("f16_mmac", 128, 256, 16, 2, 4, 8, 8, True, False, 8),
            ("f16_mmac", 256, 128, 16, 4, 2, 8, 8, True, False, 8),
            ("f32_mmac", 32, 64, 16, 2, 2, 4, 4, True, False, 4),
            ("f32_mmac", 64, 64, 16, 2, 2, 4, 4, True, False, 4),
            ("f32_mmac", 64, 64, 16, 2, 2, 4, 4, True, True, 4),
            ("f32_mmac", 64, 128, 16, 2, 4, 4, 4, True, False, 8),
            ("f32_mmac", 128, 64, 16, 4, 2, 4, 4, True, False, 8),
        ]
        # Focus small_decode on compact tiles, all others get full menu minus invalid LDS configs
        out = []
        for idx, (prec, bm, bn, bk, wm, wn, pa, pb, bt, db, gm) in enumerate(mmac_specs):
            if regime_id == "small_decode" and max(bm, bn) > 64:
                continue
            try:
                out.append(
                    make_mmac_gemm_hip(
                        symbol=f"mm_{regime_id}_c{idx}",
                        precision=prec,  # type: ignore[arg-type]
                        bm=bm,
                        bn=bn,
                        bk=bk,
                        wm=wm,
                        wn=wn,
                        pad_a=pa,
                        pad_b=pb,
                        b_transposed=bt,
                        double_buffer=db,
                        group_m=gm,
                        fused_epilogue=epi,  # type: ignore[arg-type]
                    )
                )
            except ValueError:
                continue
        return out

    raise ValueError(f"unsupported task_key for deep sweep: {task_key!r}")


def _time_callable_us(fn, *, warmup: int = 12, groups: int = 5, inner: int = 25) -> float:
    import torch

    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(groups):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(inner):
                fn()
            ev1.record()
            torch.cuda.synchronize()
            samples.append((ev0.elapsed_time(ev1) * 1000.0) / inner)
    return float(statistics.median(samples))


def _make_extra_cases(task_key: str, dims: Sequence[int], axes: Sequence[str], task) -> list[tuple[str, tuple]]:
    import torch

    base_row = {ax: int(v) for ax, v in zip(axes, dims)}
    cases: list[tuple[str, tuple]] = []
    for pat, seed in (("uniform", 2026), ("uniform", 2027), ("zeros", 0), ("tail_probe", 0)):
        row = {**base_row, "pattern": pat, "seed": seed}
        inputs = tuple(t.to("cuda") for t in task.reference.make_inputs(row))
        cases.append((f"{pat}-s{seed}", inputs))

    if task_key == "reduce_sum_v1":
        m, n = int(dims[0]), int(dims[1])
        ones = (torch.ones((m, n), dtype=torch.float16, device="cuda"),)
        cases.append(("ones", ones))
        cancel = torch.zeros((m, n), dtype=torch.float16, device="cuda")
        if n >= 3:
            cancel[:, 0] = 2048.0
            cancel[:, 1] = -2048.0
            cancel[:, -1] = 0.5
        cases.append(("cancel_tail", (cancel,)))
    elif task_key == "layernorm_compat_v1":
        m, n = int(dims[0]), int(dims[1])
        near = torch.full((m, n), 1.0, dtype=torch.float16, device="cuda")
        near[:, -1] = 1.0009765625
        g = torch.ones((n,), dtype=torch.float16, device="cuda")
        b = torch.zeros((n,), dtype=torch.float16, device="cuda")
        cases.append(("near_const", (near, g, b)))
    elif task_key == "matmul_bias_silu_v1":
        row59 = {**base_row, "pattern": "uniform", "seed": 59007}
        inp59 = tuple(t.to("cuda") for t in task.reference.make_inputs(row59))
        cases.append(("uniform-s59007", inp59))
        neg_a = (-inp59[0].clone(), inp59[1].clone(), inp59[2].clone())
        cases.append(("uniform-s59007-negA", neg_a))
        # Direct rounding witness isolating C and D rounding
        m, n, k = int(dims[0]), int(dims[1]), int(dims[2])
        if k >= 2:
            wa = torch.zeros((m, k), dtype=torch.float16, device="cuda")
            wb = torch.zeros((k, n), dtype=torch.float16, device="cuda")
            wbias = torch.zeros((n,), dtype=torch.float16, device="cuda")
            wa[:, 0] = 1.0
            wa[:, 1] = 0.000244140625
            wb[0, :] = 2.0
            wb[1, :] = 1.0
            wbias[:] = 0.0009765625
            cases.append(("dual_round_witness", (wa, wb, wbias)))
    return cases


def _sweep_regime(
    *,
    task_key: str,
    regime_id: str,
    rows: Sequence[Mapping[str, Any]],
    work_dir: Path,
    compiler: DTKHipccBackend,
    abi,
    task,
    atol: float,
    rtol: float,
    kernel_gen: str = "v2",
    enable_extended_catalog: bool = False,
) -> dict[str, Any]:
    import torch

    is_matmul = task_key in ("matmul_v1", "matmul_bias_silu_v1")
    out_dtype = getattr(torch, task.output_dtype)

    # Pre-materialize reference inputs, FP32 ref timings, and optional FP16 library timings
    shape_data: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row["shape_id"])
        dims = [int(v) for v in row["values"]]
        cases = _make_extra_cases(task_key, dims, abi.axes, task)
        uniform_inputs = cases[0][1]
        out_shape = task.output_shape(uniform_inputs)

        def ref_call():
            return task.reference.reference(*uniform_inputs)

        ref_us = _time_callable_us(ref_call, warmup=8, groups=5, inner=15)
        lib_us = None
        if task_key == "matmul_v1":
            lib_us = _time_callable_us(lambda: torch.mm(uniform_inputs[0], uniform_inputs[1]), warmup=8, groups=5, inner=20)
        elif task_key == "matmul_bias_silu_v1":
            lib_us = _time_callable_us(
                lambda: torch.nn.functional.silu(torch.mm(uniform_inputs[0], uniform_inputs[1]) + uniform_inputs[2]),
                warmup=8,
                groups=5,
                inner=20,
            )

        expected_map = {name: task.reference.reference(*inp) for name, inp in cases}
        shape_data[sid] = {
            "dims": dims,
            "cases": cases,
            "expected": expected_map,
            "uniform_inputs": uniform_inputs,
            "out_shape": out_shape,
            "ref_us": ref_us,
            "lib_us": lib_us,
        }

    candidates = candidate_grid(
        task_key,
        regime_id,
        kernel_gen=kernel_gen,
        enable_extended_catalog=enable_extended_catalog,
    )
    results: list[dict[str, Any]] = []
    passed_ranked: list[tuple[float, dict[str, Any], GeneratedHIPKernel]] = []
    best_entry: dict[str, Any] | None = None
    best_kernel: GeneratedHIPKernel | None = None
    best_geo = -1.0

    for idx, gk in enumerate(candidates):
        variant = HIPRegimeVariant(
            regime_id=regime_id,
            hip_source=gk.hip_source,
            launch_spec=gk.launch_spec,
            primitive_id=gk.primitive_id,
        )
        gate0 = preflight_hip_variant(abi, variant, rows)
        if not gate0.passed:
            results.append({"symbol": gk.symbol, "knobs": gk.knobs, "status": "gate0_fail", "errors": gate0.errors})
            continue

        compile_ok = True
        compile_err = ""
        isa_summary: dict[str, Any] | None = None
        per_shape: dict[str, dict[str, Any]] = {}
        numeric_ok = True
        fail_detail = ""
        speedups_vs_ref: list[float] = []

        for sid, sdata in shape_data.items():
            dims = sdata["dims"]
            key = "x".join(map(str, dims))
            resolved = gk.launch_spec.resolve_for_dims(abi.axes, dims, len(abi.args))
            full_src = abi.render_abi_preamble(dims, gk.symbol) + "\n" + gk.hip_source
            try:
                art = compiler.compile_code_object(
                    full_src,
                    work_dir / "compile" / f"c{idx}_{gk.knobs.get('precision', 'std')}",
                    f"{gk.symbol}_{key}",
                    emit_assembly=(isa_summary is None),
                )
            except Exception as exc:
                compile_ok = False
                compile_err = str(exc)[-600:]
                break

            if isa_summary is None and art.asm_text:
                bt = resolved["block"][0] * resolved["block"][1] * resolved["block"][2]
                isa_summary = analyze_gfx936_assembly(
                    art.asm_text,
                    block_threads=bt,
                    dynamic_lds_bytes=resolved["shared"],
                    is_matmul=is_matmul,
                )

            graph = {
                "binaries": [base64.b64encode(art.elf_bytes).decode("ascii")],
                "calls": resolve_launch_calls(resolved, binary=0),
                "workspace": resolved["workspace"],
            }
            io_stub = [[list(t.shape), str(t.dtype).split(".")[-1]] for t in sdata["uniform_inputs"]] + [
                [list(sdata["out_shape"]), task.output_dtype]
            ]
            checked_graph(graph, len(io_stub))
            lg = LaunchGraph(graph, io_stub)
            fn, _ = prepare_launch_or_fallback(lg)

            # Full correctness across all patterns + witness probes
            max_err_seen = 0.0
            for cname, inp in sdata["cases"]:
                out = torch.full(sdata["out_shape"], float("nan"), dtype=out_dtype, device="cuda")
                fn(*inp, out)
                torch.cuda.synchronize()
                exp = sdata["expected"][cname]
                if not bool(torch.isfinite(out).all()):
                    numeric_ok = False
                    fail_detail = f"{sid}/{cname}: nonfinite_output"
                    break
                delta = (out - exp).abs()
                bad = int((delta > atol + rtol * exp.abs()).sum().item())
                me = float(delta.max().item())
                max_err_seen = max(max_err_seen, me)
                if bad > 0:
                    numeric_ok = False
                    fail_detail = f"{sid}/{cname}: bad={bad} max_err={me:.6g}"
                    break
            if not numeric_ok:
                break

            u_inp = sdata["uniform_inputs"]
            o_shape = sdata["out_shape"]

            def timed_call():
                out = torch.empty(o_shape, dtype=out_dtype, device="cuda")
                fn(*u_inp, out)
                return out

            cand_us = _time_callable_us(timed_call, warmup=10, groups=5, inner=25)
            sp_ref = sdata["ref_us"] / cand_us
            sp_lib = (sdata["lib_us"] / cand_us) if sdata["lib_us"] is not None else None
            speedups_vs_ref.append(sp_ref)
            per_shape[sid] = {
                "cand_us": round(cand_us, 3),
                "ref_us": round(sdata["ref_us"], 3),
                "vs_ref_speedup": round(sp_ref, 4),
                "lib_us": round(sdata["lib_us"], 3) if sdata["lib_us"] is not None else None,
                "vs_lib_speedup": round(sp_lib, 4) if sp_lib is not None else None,
                "max_abs_error": round(max_err_seen, 8),
                "grid": resolved["grid"],
                "block": resolved["block"],
            }

        if not compile_ok:
            results.append({"symbol": gk.symbol, "knobs": gk.knobs, "status": "compile_fail", "error": compile_err})
            continue
        if not numeric_ok:
            results.append({"symbol": gk.symbol, "knobs": gk.knobs, "status": "numeric_fail", "detail": fail_detail, "isa": isa_summary})
            continue

        geo = _geomean(speedups_vs_ref) or 0.0
        entry = {
            "symbol": gk.symbol,
            "knobs": gk.knobs,
            "primitive_id": gk.primitive_id,
            "status": "pass",
            "geomean_vs_ref": round(geo, 4),
            "per_shape": per_shape,
            "isa": isa_summary,
        }
        results.append(entry)
        print(
            f"  [{task_key}/{regime_id}] {gk.symbol:24s} PASS geo={geo:6.3f}x "
            f"vgpr={isa_summary.get('vgpr_count') if isa_summary else '-'} "
            f"lds={isa_summary.get('lds_total_bytes') if isa_summary else '-'} "
            f"mmac={isa_summary.get('v_mmac_count') if isa_summary else '-'} "
            f"knobs={gk.knobs}",
            flush=True,
        )
        passed_ranked.append((geo, entry, gk))
        if geo > best_geo:
            best_geo = geo
            best_entry = entry
            best_kernel = gk

    passed_ranked.sort(key=lambda item: item[0], reverse=True)
    # Jitter-resistant GPU-event re-timing shootout on top-5 candidates (prevents flaky single-pass selection!)
    if len(passed_ranked) > 1 and task_key in ("matmul_v1", "matmul_bias_silu_v1"):
        shortlist = passed_ranked[:5]
        retimed: list[tuple[float, dict[str, Any], GeneratedHIPKernel]] = []
        # Re-compile/cache launchers already needed only for top-5
        for _, entry, gk in shortlist:
            sp_list = []
            for sid, sdata in shape_data.items():
                dims = sdata["dims"]
                key = "x".join(map(str, dims))
                resolved = gk.launch_spec.resolve_for_dims(abi.axes, dims, len(abi.args))
                c_idx = candidates.index(gk)
                full_src = abi.render_abi_preamble(dims, gk.symbol) + "\n" + gk.hip_source
                art = compiler.compile_code_object(
                    full_src,
                    work_dir / "compile" / f"c{c_idx}_{gk.knobs.get('precision', 'std')}",
                    f"{gk.symbol}_{key}",
                    emit_assembly=False,
                )
                graph = {
                    "binaries": [base64.b64encode(art.elf_bytes).decode("ascii")],
                    "calls": resolve_launch_calls(resolved, binary=0),
                    "workspace": resolved["workspace"],
                }
                io_stub = [[list(t.shape), str(t.dtype).split(".")[-1]] for t in sdata["uniform_inputs"]] + [
                    [list(sdata["out_shape"]), task.output_dtype]
                ]
                lg = LaunchGraph(graph, io_stub)
                fn, _ = prepare_launch_or_fallback(lg)
                u_inp = sdata["uniform_inputs"]
                o_shape = sdata["out_shape"]
                us = _time_callable_us(lambda: fn(*u_inp, torch.empty(o_shape, dtype=out_dtype, device="cuda")), warmup=20, groups=7, inner=40)
                entry["per_shape"][sid]["cand_us"] = round(us, 3)
                entry["per_shape"][sid]["vs_ref_speedup"] = round(sdata["ref_us"] / us, 4)
                if sdata["lib_us"] is not None:
                    entry["per_shape"][sid]["vs_lib_speedup"] = round(sdata["lib_us"] / us, 4)
                sp_list.append(sdata["ref_us"] / us)
            new_geo = _geomean(sp_list) or 0.0
            entry["geomean_vs_ref"] = round(new_geo, 4)
            retimed.append((new_geo, entry, gk))
        retimed.sort(key=lambda item: item[0], reverse=True)
        passed_ranked = retimed + passed_ranked[5:]
        best_geo, best_entry, best_kernel = passed_ranked[0]
        print(f"  [{task_key}/{regime_id}] SHOOTOUT WINNER {best_kernel.symbol}: geo={best_geo:.3f}x per_shape={ {s: v['cand_us'] for s, v in best_entry['per_shape'].items()} }", flush=True)

    numeric_fail_examples = [
        {"symbol": r["symbol"], "precision": r["knobs"].get("precision"), "detail": r.get("detail")}
        for r in results
        if r.get("status") == "numeric_fail"
    ][:6]
    return {
        "regime_id": regime_id,
        "shapes": [str(r["shape_id"]) for r in rows],
        "candidates_tested": len(candidates),
        "candidates_passed": len(passed_ranked),
        "numeric_fail_count": sum(1 for r in results if r.get("status") == "numeric_fail"),
        "numeric_fail_examples": numeric_fail_examples,
        "best": best_entry,
        "best_kernel": best_kernel,
        "top_kernels": [(e, k) for _, e, k in passed_ranked[:5]],
        "all_results": results,
    }


def run_deep_optimize(args: argparse.Namespace) -> int:
    import torch

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_compute_card_selection(args.card)

    selected_card, bound_env = admit_bw1000_compute_card(
        out_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    if selected_card["runtime_index"] != args.card:
        raise RuntimeError(
            f"Requested card {args.card} unavailable; admitted {selected_card['runtime_index']} instead. "
            "Pass --card explicitly to avoid contending with active cards."
        )

    import os
    os.environ["HIP_VISIBLE_DEVICES"] = str(selected_card["runtime_index"])
    os.environ["HLK_DEVICE_INDEX"] = str(selected_card["runtime_index"])
    os.environ["HLK_DEVICE_PCI"] = str(selected_card["pci_bus_id"])
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    os.environ.pop("HLK_PREPARED_LAUNCH_BINDING", None)
    torch.set_num_threads(1)

    task_key = args.task
    shape_spec = args.shape_spec
    adapter = get_task_adapter(task_key)
    task = adapter.task
    _, policy = adapter.load_contract("all", shape_spec=shape_spec)
    atol = float(policy["tolerance"]["atol"])
    rtol = float(policy["tolerance"]["rtol"])

    abi = build_task_abi_contract(task_key, shape_spec=shape_spec)
    cfg = load_hip_regime_config()
    loaded_spec = load_shape_spec(shape_spec)
    shapes = task_shapes(task_key, spec=loaded_spec)
    grouped = partition_task_shapes(task_key, shapes, config=cfg)

    compiler = DTKHipccBackend()
    portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec)
    store = CandidateStore(STORE)
    g0_bundle = register_portfolio_bundle(store, portfolio, shape_spec=shape_spec)

    if args.cpu_affinity.strip().lower() == "auto":
        resolved_affinity = [int(resolve_numa_local_cpu(selected_card["runtime_index"], selected_card.get("pci_bus_id"))["cpu"])]
    else:
        resolved_affinity = [int(c) for c in args.cpu_affinity.split(",")]
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=task_key,
        selected_card=selected_card,
        env=bound_env,
        shape_spec=shape_spec,
        cpu_affinity=resolved_affinity,
    )
    print(f"=== [{task_key}] Running G0 baseline evaluation on Card {selected_card['runtime_index']} ({selected_card['pci_bus_id']}) ===", flush=True)
    g0_report, g0_rep_path = evaluator.run_evaluate_cli(g0_bundle.id, out_dir / "g0-baseline-eval", check_only=False)
    if g0_report.get("status") != "provisional_pass" or g0_rep_path is None:
        raise RuntimeError(f"G0 baseline evaluation failed: {g0_report.get('status')}")
    g0_metrics = _extract_timing_metrics(g0_report)

    sweep_summary: dict[str, Any] = {}
    top_kernels_by_regime: dict[str, list[tuple[dict[str, Any], GeneratedHIPKernel]]] = {}
    opt_portfolio = portfolio
    promoted_regimes: list[str] = []
    only_regimes = {x.strip() for x in args.only_regimes.split(",") if x.strip()} if args.only_regimes else None

    for rid, rows in grouped.items():
        if only_regimes is not None and rid not in only_regimes:
            print(f"=== [{task_key}] Skipping regime '{rid}' (--only-regimes filter) ===", flush=True)
            continue
        print(f"=== [{task_key}] Sweeping regime '{rid}' ({[r['shape_id'] for r in rows]}) [gen={args.kernel_gen}] ===", flush=True)
        res = _sweep_regime(
            task_key=task_key,
            regime_id=rid,
            rows=rows,
            work_dir=out_dir / "sweep" / rid,
            compiler=compiler,
            abi=abi,
            task=task,
            atol=atol,
            rtol=rtol,
            kernel_gen=args.kernel_gen,
            enable_extended_catalog=args.enable_extended_catalog,
        )
        best_kernel: GeneratedHIPKernel | None = res.pop("best_kernel")
        top_kernels = res.pop("top_kernels")
        sweep_summary[rid] = res
        if best_kernel is None:
            print(f"  [{task_key}/{rid}] NO passing candidate; retaining frozen G0.", flush=True)
            continue
        # Only adopt regime variant if its screen beats G0 on geometric mean
        g0_refs = [
            float(g0_metrics[str(r["shape_id"])]["vs_pytorch_speedup"])
            for r in rows
            if g0_metrics.get(str(r["shape_id"]), {}).get("vs_pytorch_speedup")
        ]
        g0_geo = _geomean(g0_refs) or 0.0
        cand_geo = float(res["best"]["geomean_vs_ref"])
        if cand_geo >= g0_geo * 1.01 or args.force_adopt:
            top_kernels_by_regime[rid] = top_kernels
            variant = HIPRegimeVariant(
                regime_id=rid,
                hip_source=best_kernel.hip_source,
                launch_spec=best_kernel.launch_spec,
                primitive_id=best_kernel.primitive_id,
                parent_regime_source=g0_bundle.id,
                round_index=1,
            )
            opt_portfolio = opt_portfolio.with_variant(variant)
            promoted_regimes.append(rid)
            print(f"  [{task_key}/{rid}] SELECTED {best_kernel.symbol}: screen_geo={cand_geo:.3f}x vs G0_geo={g0_geo:.3f}x", flush=True)
        else:
            print(f"  [{task_key}/{rid}] SKIPPED {best_kernel.symbol}: screen_geo={cand_geo:.3f}x <= G0_geo={g0_geo:.3f}x", flush=True)

    _write_json(out_dir / "sweep_summary.json", sweep_summary)

    opt_bundle = register_portfolio_bundle(store, opt_portfolio, shape_spec=shape_spec)
    print(f"=== [{task_key}] Official 10-shape runner.evaluate on optimized portfolio {opt_bundle.id[:12]} ===", flush=True)
    opt_report, opt_rep_path = evaluator.run_evaluate_cli(opt_bundle.id, out_dir / "opt-full-eval", check_only=False)
    if opt_report.get("status") != "provisional_pass" or opt_rep_path is None:
        raise RuntimeError(f"Optimized portfolio failed official runner.evaluate: {opt_report.get('status')}")
    opt_metrics = _extract_timing_metrics(opt_report)

    # Check per-regime same-card 2 A/A + 3 A/B runner.compare confirmation (with optional top-K fallback)
    regime_confirmations: dict[str, Any] = {}
    final_portfolio = portfolio
    final_kept_regimes: list[str] = []
    if args.confirm_five_windows and promoted_regimes:
        for rid in promoted_regimes:
            sids = [str(r["shape_id"]) for r in grouped[rid]]
            cands_to_try = top_kernels_by_regime.get(rid, [])[: max(1, args.top_k_confirm)]
            attempts: list[dict[str, Any]] = []
            kept_kernel = None
            for rank_idx, (c_entry, c_gk) in enumerate(cands_to_try):
                if rank_idx == 0:
                    cand_bundle = opt_bundle
                    c_out = out_dir / "confirm" / rid
                else:
                    temp_port = portfolio.with_variant(
                        HIPRegimeVariant(
                            regime_id=rid,
                            hip_source=c_gk.hip_source,
                            launch_spec=c_gk.launch_spec,
                            primitive_id=c_gk.primitive_id,
                            parent_regime_source=g0_bundle.id,
                            round_index=1,
                        )
                    )
                    cand_bundle = register_portfolio_bundle(store, temp_port, shape_spec=shape_spec)
                    c_out = out_dir / "confirm" / rid / f"fallback_r{rank_idx}_{c_gk.symbol}"
                print(
                    f"=== [{task_key}] Official 2 A/A + 3 A/B confirmation for '{rid}' "
                    f"rank={rank_idx} {c_gk.symbol} ({sids}) ===",
                    flush=True,
                )
                runs = evaluator.compare_five_windows(g0_bundle.id, cand_bundle.id, sids, c_out)
                assess = assess_windows(runs, sids)
                min_sp = {sid: round(min(assess["shapes"][sid]["speedups"]), 4) for sid in sids}
                statuses = {sid: assess["shapes"][sid]["status"] for sid in sids}
                g_min = _geomean(list(min_sp.values())) or 1.0
                keep = all(st != "loss" for st in statuses.values()) and any(st == "gain" for st in statuses.values())
                rec = {
                    "symbol": c_gk.symbol,
                    "rank": rank_idx,
                    "knobs": c_gk.knobs,
                    "statuses": statuses,
                    "min_speedups_vs_g0": min_sp,
                    "geomean_min_vs_g0": round(g_min, 4),
                    "kept": keep,
                    "threshold": assess.get("threshold"),
                }
                attempts.append(rec)
                if keep:
                    kept_kernel = c_gk
                    sweep_summary[rid]["selected_after_confirm"] = c_entry
                    break
            final_rec = dict(attempts[-1])
            if len(attempts) > 1:
                final_rec["attempts"] = attempts
            regime_confirmations[rid] = final_rec
            if kept_kernel is not None:
                final_portfolio = final_portfolio.with_variant(
                    HIPRegimeVariant(
                        regime_id=rid,
                        hip_source=kept_kernel.hip_source,
                        launch_spec=kept_kernel.launch_spec,
                        primitive_id=kept_kernel.primitive_id,
                        parent_regime_source=g0_bundle.id,
                        round_index=1,
                    )
                )
                final_kept_regimes.append(rid)
        if set(final_kept_regimes) != set(promoted_regimes) or any(
            regime_confirmations[rid].get("rank", 0) > 0 for rid in final_kept_regimes
        ):
            opt_bundle = register_portfolio_bundle(store, final_portfolio, shape_spec=shape_spec)
            opt_report, opt_rep_path = evaluator.run_evaluate_cli(opt_bundle.id, out_dir / "final-kept-eval", check_only=False)
            opt_metrics = _extract_timing_metrics(opt_report)
    else:
        final_portfolio = opt_portfolio
        final_kept_regimes = list(promoted_regimes)

    # Real hipprof Triple-PMC on anchor shapes (G0 vs Final)
    pmc_diffs: dict[str, Any] = {}
    if args.collect_pmc and final_kept_regimes:
        for rid in final_kept_regimes:
            anchor_sid = str(grouped[rid][0]["shape_id"])
            try:
                p_g0 = evaluator.collect_triple_pmc(g0_bundle.id, anchor_sid, out_dir / "pmc" / rid / "g0")
                p_opt = evaluator.collect_triple_pmc(opt_bundle.id, anchor_sid, out_dir / "pmc" / rid / "opt")
                cand_isa = ((sweep_summary[rid].get("selected_after_confirm") or sweep_summary[rid].get("best")) or {}).get("isa")
                pmc_diffs[rid] = {
                    "anchor_shape": anchor_sid,
                    "g0_pmc": (p_g0 or {}).get("kernels", [None])[0] if (p_g0 or {}).get("kernels") else None,
                    "opt_pmc": (p_opt or {}).get("kernels", [None])[0] if (p_opt or {}).get("kernels") else None,
                    "opt_isa": cand_isa,
                    "diff": build_parent_candidate_diff(None, cand_isa, p_g0, p_opt),
                }
            except Exception as exc:
                pmc_diffs[rid] = {"anchor_shape": anchor_sid, "error": str(exc)[:400]}

    # Zero-tuning unseen holdout check (`configs/paired_agent_holdout_v1.json`)
    holdout_results: dict[str, Any] = {}
    holdout_path = Path(args.holdout_spec)
    if args.check_holdout and holdout_path.is_file():
        h_spec = load_shape_spec(holdout_path)
        if task_key in {row["task_key"] for row in h_spec["tasks"]}:
            print(f"=== [{task_key}] Zero-tuning unseen holdout evaluation ===", flush=True)
            h_eval = LiveBW1000EvaluatorBackend(
                task_key=task_key,
                selected_card=selected_card,
                env=bound_env,
                shape_spec=str(holdout_path),
                cpu_affinity=resolved_affinity,
            )
            h_g0_bundle = register_portfolio_bundle(
                store,
                initialize_portfolio_from_frozen_g0(task_key, shape_spec=str(holdout_path)),
                shape_spec=str(holdout_path),
            )
            h_opt_portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=str(holdout_path))
            for rid in final_kept_regimes:
                h_opt_portfolio = h_opt_portfolio.with_variant(final_portfolio.variants[rid])
            h_opt_bundle = register_portfolio_bundle(store, h_opt_portfolio, shape_spec=str(holdout_path))
            hg0_rep, _ = h_eval.run_evaluate_cli(h_g0_bundle.id, out_dir / "holdout-g0-eval", check_only=False)
            hopt_rep, _ = h_eval.run_evaluate_cli(h_opt_bundle.id, out_dir / "holdout-opt-eval", check_only=False)
            holdout_results = {
                "g0_status": hg0_rep.get("status"),
                "opt_status": hopt_rep.get("status"),
                "g0_metrics": _extract_timing_metrics(hg0_rep) if hg0_rep.get("status") == "provisional_pass" else {},
                "opt_metrics": _extract_timing_metrics(hopt_rep) if hopt_rep.get("status") == "provisional_pass" else {},
            }

    # Build final 10-shape comparison table (separate denominators!)
    table_rows = []
    vs_g0_list, vs_pt_g0_list, vs_pt_opt_list = [], [], []
    pass_g0 = 0
    pass_opt = 0
    for r in shapes:
        sid = str(r["shape_id"])
        rid = str(next(k for k, rs in grouped.items() if any(str(x["shape_id"]) == sid for x in rs)))
        m0 = g0_metrics.get(sid) or {}
        mf = opt_metrics.get(sid) or {}
        u0 = m0.get("g0_median_us")
        uf = mf.get("g0_median_us")
        pt_u = mf.get("pytorch_median_us")
        sp0 = m0.get("vs_pytorch_speedup")
        spf = mf.get("vs_pytorch_speedup")
        ratio_g0 = (u0 / uf) if (u0 and uf and uf > 0) else None
        if ratio_g0:
            vs_g0_list.append(ratio_g0)
        if sp0:
            vs_pt_g0_list.append(sp0)
            if sp0 >= 1.5:
                pass_g0 += 1
        if spf:
            vs_pt_opt_list.append(spf)
            if spf >= 1.5:
                pass_opt += 1
        lib_us = None
        vs_lib = None
        best_s = (sweep_summary.get(rid) or {}).get("selected_after_confirm") or (sweep_summary.get(rid) or {}).get("best") or {}
        ps = (best_s.get("per_shape") or {}).get(sid) or {}
        if ps.get("lib_us") is not None and uf:
            lib_us = ps["lib_us"]
            vs_lib = round(lib_us / uf, 4)
        table_rows.append({
            "shape_id": sid,
            "dims": r["values"],
            "regime_id": rid,
            "promoted": rid in final_kept_regimes,
            "g0_us": u0,
            "opt_us": uf,
            "pytorch_ref_us": pt_u,
            "g0_vs_pytorch": sp0,
            "opt_vs_pytorch": spf,
            "opt_vs_g0": round(ratio_g0, 4) if ratio_g0 else None,
            "fp16_lib_screen_us": lib_us,
            "opt_vs_fp16_lib_est": vs_lib,
        })

    final_doc = {
        "schema_version": 1,
        "task_key": task_key,
        "device_index": selected_card["runtime_index"],
        "device_pci": selected_card["pci_bus_id"],
        "g0_bundle_id": g0_bundle.id,
        "final_bundle_id": opt_bundle.id,
        "promoted_regimes": final_kept_regimes,
        "formal_performance_eligible": False,
        "catalog_track": "B_extended" if args.enable_extended_catalog else "A_fair_v7",
        "enable_extended_catalog": bool(args.enable_extended_catalog),
        "summary": {
            "pass_1_5x_g0": pass_g0,
            "pass_1_5x_opt": pass_opt,
            "geomean_vs_g0": round(_geomean(vs_g0_list) or 1.0, 4),
            "geomean_g0_vs_pytorch": round(_geomean(vs_pt_g0_list) or 1.0, 4),
            "geomean_opt_vs_pytorch": round(_geomean(vs_pt_opt_list) or 1.0, 4),
        },
        "ten_shape_table": table_rows,
        "regime_confirmations": regime_confirmations,
        "pmc_diffs": pmc_diffs,
        "holdout": holdout_results,
        "holdout_spec": str(args.holdout_spec),
    }
    _write_json(out_dir / "deep_opt_result.json", final_doc)

    # Also print a clean Markdown summary
    print(f"\n### {task_key} (Card {selected_card['runtime_index']} / {selected_card['pci_bus_id']})")
    print(
        f"- `>=1.5x vs PyTorch`: **{pass_g0}/10 → {pass_opt}/10** | "
        f"10-shape geomean: **`{final_doc['summary']['geomean_vs_g0']}x vs G0`**, "
        f"`{final_doc['summary']['geomean_g0_vs_pytorch']}x → {final_doc['summary']['geomean_opt_vs_pytorch']}x vs PyTorch`"
    )
    print("| Shape | Dims | Regime | Promoted | G0 (us) | Opt (us) | PT Ref (us) | Opt/G0 | Opt/PT | FP16 Lib (us) | Opt/Lib |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in table_rows:
        lib_ratio = f"{row['opt_vs_fp16_lib_est']}x" if row["opt_vs_fp16_lib_est"] is not None else "-"
        print(
            f"| {row['shape_id']} | {'x'.join(map(str, row['dims']))} | {row['regime_id']} | {'YES' if row['promoted'] else 'no'} "
            f"| {row['g0_us']} | {row['opt_us']} | {row['pytorch_ref_us']} "
            f"| {row['opt_vs_g0']}x | {row['opt_vs_pytorch']}x | {row['fp16_lib_screen_us'] or '-'} | {lib_ratio} |"
        )
    if holdout_results:
        print(f"- Unseen Holdout (`paired-agent-holdout-v1`): g0={holdout_results['g0_status']}, opt={holdout_results['opt_status']}")
        for sid, m in sorted(holdout_results.get("opt_metrics", {}).items()):
            gm = holdout_results.get("g0_metrics", {}).get(sid, {})
            u0, uf = gm.get("g0_median_us"), m.get("g0_median_us")
            r = round(u0 / uf, 3) if (u0 and uf and uf > 0) else "-"
            print(f"  - `{sid}`: G0={u0}us ({gm.get('vs_pytorch_speedup')}x vs PT) -> Opt={uf}us ({m.get('vs_pytorch_speedup')}x vs PT) | {r}x vs G0")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        choices=(
            "add_relu_fp16_v1",
            "silu_fp16_dev_v1",
            "swiglu_fp16_v1",
            "reduce_sum_v1",
            "softmax_v1",
            "rmsnorm_v1",
            "layernorm_compat_v1",
            "residual_rmsnorm_v1",
            "matmul_v1",
            "matmul_bias_silu_v1",
        ),
    )
    parser.add_argument("--card", type=int, required=True, help="Explicit idle card strictly in {4,5,6,7} (never 0-3).")
    parser.add_argument("--cpu-affinity", default="16")
    parser.add_argument("--shape-spec", default="configs/thesis_dev_v2_shapes.json")
    parser.add_argument("--holdout-spec", default="configs/paired_agent_holdout_v1.json")
    parser.add_argument("--min-free-gib", type=int, default=40)
    parser.add_argument("--max-busy", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--confirm-five-windows", action="store_true")
    parser.add_argument("--collect-pmc", action="store_true")
    parser.add_argument("--check-holdout", action="store_true")
    parser.add_argument("--force-adopt", action="store_true")
    parser.add_argument("--kernel-gen", default="v2", choices=("v1", "v2", "v3"))
    parser.add_argument("--enable-extended-catalog", action="store_true", help="Track B: merge v2 with kmaj split_k=1 candidates.")
    parser.add_argument("--only-regimes", default="")
    parser.add_argument("--top-k-confirm", type=int, default=1)
    args = parser.parse_args(argv)
    return run_deep_optimize(args)


if __name__ == "__main__":
    raise SystemExit(main())
