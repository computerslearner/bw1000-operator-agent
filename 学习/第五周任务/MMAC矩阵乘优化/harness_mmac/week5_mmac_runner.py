"""Week 5 MMAC FP16->FP32->FP16 Matrix Multiplication Optimization Harness.

Upgraded with P1-P5 safeguards:
- TileLang-Hygon syntax & MMAC quick-card injected upfront
- AST preflight (no torch.mm fallback, no future annotations, reversal explanation required)
- Compiled HIP audit verifying v_mmac presence & sync count
- Non-divisible K (K % 32 != 0) correctness gate (256x270x256, 512x530x512, 1024x1040x1024)
- 3 independent paired windows vs faster existing MMAC parent AND same-card FP16 torch.mm
- Budget exploration gate (must test 2 valid candidates before retaining parent)
"""
import argparse
import ast
import csv
import difflib
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

HARNESS_DIR = Path(__file__).resolve().parent
WEEK5_ROOT = HARNESS_DIR.parents[1]
REDUCE_HARNESS_DIR = WEEK5_ROOT / "ReduceSum结构优化" / "harness_v5"
for _p in (str(HARNESS_DIR), str(REDUCE_HARNESS_DIR), str(WEEK5_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from structural_validator import (
    _check_ast_safety,
    audit_compiled_hip,
    compute_compiled_fingerprint,
)
from resource_estimator import estimate_mmac_resources
from dispatch_composer import compose_hybrid_mmac_source, compose_mmac_source
from opt_engine.aa_guard import AAUnsafeError, run_aa_with_stability_gate
from opt_engine.bottleneck_analyzer import analyze_kernel_bottleneck, diff_parent_vs_candidate
from opt_engine.gfx936_microarch import get_compact_microarch_card
from opt_engine.hip_direct_backend import compose_hip_mmac_module_source
from opt_engine.isa_analyzer import compile_and_analyze_hip_isa
from opt_engine.pmc_collector import collect_triple_pmc
from opt_engine.pure_source_helpers import (
    apply_source_patches,
    build_per_shape_health_card,
    check_pure_tilelang_boundary,
    diagnose_tensor_mismatch,
    extract_tilelang_hip_source,
    validate_pure_source_causal_chain,
)

VALID_MMAC_MECHANISMS = {
    "mmac_pipeline",
    "mmac_lds_layout",
    "mmac_shape_dispatch",
    "mmac_k_tail",
    "mmac_split_k",
    "mmac_tile_and_warp",
}

SHAPE_SUITES = {
    "v1": [
        ("M1024", 1024, 1024, 1024),
        ("M2048", 2048, 2048, 2048),
    ],
    "layered10": [
        # 2 Small (square + narrow)
        ("S1_sq", 256, 256, 256),
        ("S2_narrow", 64, 1024, 512),
        # 4 Medium (square + wide prefill + tall narrow + non-32 K)
        ("M1_sq", 1024, 1024, 1024),
        ("M2_wide", 128, 2048, 4096),
        ("M3_tall", 4096, 1024, 256),
        ("M4_oddK", 512, 1040, 512),
        # 4 Large (square + LLM wide proj + tall narrow + deep-K large)
        ("L1_sq", 2048, 2048, 2048),
        ("L2_wide", 128, 3584, 18944),
        ("L3_tall", 8192, 1024, 512),
        ("L4_large_rect", 2048, 4096, 2048),
    ],
}

TARGET_SHAPES = list(SHAPE_SUITES["layered10"])

K_TAIL_SHAPES = [
    ("K270", 256, 270, 256),
    ("K530", 512, 530, 512),
    ("K1040", 1024, 1040, 1024),
]


def _get_target_shapes(suite: str, target_shape: str | None = None) -> list[tuple[str, int, int, int]]:
    if suite not in SHAPE_SUITES:
        raise ValueError(f"Unknown shape_suite {suite!r}; expected one of {sorted(SHAPE_SUITES)}")
    shapes = list(SHAPE_SUITES[suite])
    if target_shape:
        for sid, m, k, n in shapes:
            if sid == target_shape:
                return [(sid, m, k, n)]
        for s_list in SHAPE_SUITES.values():
            for sid, m, k, n in s_list:
                if sid == target_shape:
                    return [(sid, m, k, n)]
        raise ValueError(f"Unknown target_shape {target_shape!r}")
    return shapes

MMAC_CHEATSHEET = """TileLang-Hygon (0.1.12 / gfx936) Verified MMAC Quick-Card:
1. NEVER write `from __future__ import annotations`.
2. Module contract: `def build(m, k, n):` returning `fn(A, B, C)` where A(m,k), B(k,n), C(m,n) are float16 on CUDA/HCU, accumulated in float32, cast to float16 on store.
3. ALWAYS include `_GFX936_FP16_MMAC` macro via `T.import_source(_GFX936_FP16_MMAC)` inside `with T.Kernel(...)`.
4. Verified single-factor knobs on gfx936 (80 CU, 64 KiB LDS/block):
   - Software pipeline: `for bk in T.Pipelined(k // tile_k, num_stages=2):` (watch LDS 16->32 KiB and VGPR/scratch; num_stages=3 often spills).
   - LDS layout: `T.annotate_layout({left: tilelang.layout.make_swizzled_layout(left), right: tilelang.layout.make_swizzled_layout(right)})` or `tile_k=16/32/64` or `128x64` / `64x128` tiles.
   - K non-32-divisible tail: use `T.ceildiv(k, tile_k)` with `T.if_then_else(gm < m and gk < k, A[gm, gk], T.Cast("float16", 0.0))` so `K=270/530/1040` pass with `v_mmac`.
5. NEVER call `torch.mm`/`torch.matmul` or hardcode `1024`/`2048` constants (use generic CU block-count heuristics like `((m+127)//128)*((n+127)//128) >= 80`)."""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_hardware_and_parent",
            "description": "Read Monday BW1000 HCU4 hardware snapshot, parent_mmac.py source, 1024^3 & 2048^3 MMAC64/MMAC128/torch.mm baselines, MMAC128 2048^3 PMC counters (L1 stall 14.52%, LDS bank conflict 8.57%, VGPR 136), TileLang MMAC quick-card, and MatMul Skill.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_mmac_config",
            "description": "Zero-GPU pre-launch hardware resource estimator for BW1000 (gfx936: 80 CU, 64 KiB LDS/block & per CU, 2560 threads/CU). Evaluates a list of candidate (tile_m, tile_n, tile_k, threads, num_stages, swizzle) configs on 1024^3 and 2048^3, returning LDS bytes, max blocks/CU by LDS & threads, grid blocks, CU fill ratio, feasibility, and residency/underfill warnings BEFORE spending GPU budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "configs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "tile_m": {"type": "integer"},
                                "tile_n": {"type": "integer"},
                                "tile_k": {"type": "integer"},
                                "threads": {"type": "integer"},
                                "num_stages": {"type": "integer"},
                                "swizzle": {"type": "boolean"},
                                "panel_size": {"type": "integer"},
                                "warp_policy": {"type": "string", "enum": ["Square", "FullRow", "FullCol"]},
                                "k_pack": {"type": "integer"},
                                "vec_epilogue": {"type": "boolean"},
                            },
                            "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["configs"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "micro_sweep_mmac",
            "description": "Fast deterministic hardware micro-sweep on HCU4 for any target shape_id in the active shape suite (e.g., S1_sq, S2_narrow, M1_sq, M2_wide, M3_tall, M4_oddK, L1_sq, L2_wide, L3_tall, L4_large_rect). Pre-filters infeasible configs via resource_estimator, compiles up to 8 configs, checks v_mmac presence & 1-seed correctness, and runs fast paired timing vs parent_mmac, returning a ranked table WITHOUT consuming formal candidate budget (max 6 sweeps per session).",
            "parameters": {
                "type": "object",
                "properties": {
                    "shape_id": {"type": "string"},
                    "configs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "tile_m": {"type": "integer"},
                                "tile_n": {"type": "integer"},
                                "tile_k": {"type": "integer"},
                                "threads": {"type": "integer"},
                                "num_stages": {"type": "integer"},
                                "swizzle": {"type": "boolean"},
                                "panel_size": {"type": "integer"},
                                "warp_policy": {"type": "string", "enum": ["Square", "FullRow", "FullCol"]},
                                "k_pack": {"type": "integer"},
                                "vec_epilogue": {"type": "boolean"},
                                "backend": {"type": "string", "enum": ["tilelang", "hip_direct", "hybrid"]},
                                "warps_m": {"type": "integer"},
                                "warps_n": {"type": "integer"},
                                "reg_prefetch": {"type": "boolean"},
                            },
                            "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["shape_id", "configs"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compose_and_verify_dispatch",
            "description": "Auto-compose a clean, non-hardcoded unified build(m, k, n) dispatching across small/narrow, mid_cfg, and large_cfg (supporting both TileLang with fast pipelined K-tail + vec_epilogue and native hip_direct with XOR-swizzled ds_read_b64 B_lds + 128-bit uint4 C epilogue). Runs full correctness + v_mmac + gfx936 ISA audit and registers a formal candidate ready for 3-window run_paired_benchmark.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "reversal_explanation": {"type": "string"},
                    "bottleneck_hypothesis": {"type": "string"},
                    "expected_metric_change": {"type": "string"},
                    "falsification": {"type": "string"},
                    "backend": {"type": "string", "enum": ["tilelang", "hip_direct", "hybrid"]},
                    "small_cfg": {
                        "type": "object",
                        "properties": {
                            "tile_m": {"type": "integer"},
                            "tile_n": {"type": "integer"},
                            "tile_k": {"type": "integer"},
                            "threads": {"type": "integer"},
                            "num_stages": {"type": "integer"},
                            "swizzle": {"type": "boolean"},
                            "panel_size": {"type": "integer"},
                            "warp_policy": {"type": "string", "enum": ["Square", "FullRow", "FullCol"]},
                            "k_pack": {"type": "integer"},
                            "vec_epilogue": {"type": "boolean"},
                            "warps_m": {"type": "integer"},
                            "warps_n": {"type": "integer"},
                            "reg_prefetch": {"type": "boolean"},
                        },
                        "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                        "additionalProperties": False,
                    },
                    "mid_cfg": {
                        "type": "object",
                        "properties": {
                            "tile_m": {"type": "integer"},
                            "tile_n": {"type": "integer"},
                            "tile_k": {"type": "integer"},
                            "threads": {"type": "integer"},
                            "num_stages": {"type": "integer"},
                            "swizzle": {"type": "boolean"},
                            "panel_size": {"type": "integer"},
                            "warp_policy": {"type": "string", "enum": ["Square", "FullRow", "FullCol"]},
                            "k_pack": {"type": "integer"},
                            "vec_epilogue": {"type": "boolean"},
                            "warps_m": {"type": "integer"},
                            "warps_n": {"type": "integer"},
                            "reg_prefetch": {"type": "boolean"},
                        },
                        "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                        "additionalProperties": False,
                    },
                    "large_cfg": {
                        "type": "object",
                        "properties": {
                            "tile_m": {"type": "integer"},
                            "tile_n": {"type": "integer"},
                            "tile_k": {"type": "integer"},
                            "threads": {"type": "integer"},
                            "num_stages": {"type": "integer"},
                            "swizzle": {"type": "boolean"},
                            "panel_size": {"type": "integer"},
                            "warp_policy": {"type": "string", "enum": ["Square", "FullRow", "FullCol"]},
                            "k_pack": {"type": "integer"},
                            "vec_epilogue": {"type": "boolean"},
                            "warps_m": {"type": "integer"},
                            "warps_n": {"type": "integer"},
                            "reg_prefetch": {"type": "boolean"},
                        },
                        "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                        "additionalProperties": False,
                    },
                    "cu_threshold_blocks_128": {"type": "integer"},
                },
                "required": [
                    "parent_evidence_ids",
                    "reversal_explanation",
                    "bottleneck_hypothesis",
                    "expected_metric_change",
                    "falsification",
                    "mid_cfg",
                    "large_cfg",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_mmac_candidate",
            "description": "Submit a complete Python module defining build(m, k, n) with a single-factor MMAC optimization (data movement/pipeline, LDS layout/reuse, or tile/shape dispatch + K-tail). Pre-validates AST, compiles on HCU4, checks v_mmac presence via compiled_hip_audit, and runs correctness on 1024^3, 2048^3, and K%32!=0 (270, 530, 1040) + lifecycle.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "reversal_explanation": {"type": "string"},
                    "bottleneck_hypothesis": {"type": "string"},
                    "expected_metric_change": {"type": "string"},
                    "falsification": {"type": "string"},
                    "mechanism_family": {
                        "type": "string",
                        "enum": ["mmac_pipeline", "mmac_lds_layout", "mmac_shape_dispatch", "mmac_k_tail"],
                    },
                    "candidate_source": {"type": "string"},
                },
                "required": [
                    "parent_evidence_ids",
                    "reversal_explanation",
                    "bottleneck_hypothesis",
                    "expected_metric_change",
                    "falsification",
                    "mechanism_family",
                    "candidate_source",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_paired_benchmark",
            "description": "Run same-card A/A calibration and 3 independent paired processes (screen, confirm-1, confirm-2) measuring full-call wall (with normal output allocation) against both parent_mmac (MMAC64 on 1024^3, MMAC128 on 2048^3) and FP16 torch.mm.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "string"}},
                "required": ["candidate_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "profile_candidate",
            "description": "Run independent hipprof --hip-trace --stats and --pmc on 2048^3 (and 1024^3) for a valid candidate_id to inspect kernel time, VGPR, LDS, scratch/spill, LDS bank conflict %, L1 stall %, and L2 hit rate %.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "string"}},
                "required": ["candidate_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_decision",
            "description": "Finish the session by archiving a 3-window confirmed gain candidate (zero regressions) or retaining the parent (only allowed after using all valid candidate budget).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["archive_candidate", "retain_parent"]},
                    "selected_candidate_id": {"type": "string"},
                    "stop_reason": {"type": "string"},
                },
                "required": ["action", "stop_reason"],
                "additionalProperties": False,
            },
        },
    },
]

def _get_pure_source_tool_schemas(ablation_arm: str = "hw_profile_skill") -> list[dict[str, Any]]:
    """Build pure-TileLang MMAC tool schemas (zero micro_sweep / zero compose_and_verify shortcuts)."""
    mech_enum = sorted(VALID_MMAC_MECHANISMS)
    causal_props = {
        "parent_evidence_ids": {"type": "array", "items": {"type": "string"}},
        "bottleneck_hypothesis": {"type": "string"},
        "selected_skill_strategy": {"type": "string"},
        "expected_metric_change": {"type": "string"},
        "falsification": {"type": "string"},
        "mechanism_family": {"type": "string", "enum": mech_enum},
    }
    req_causal = [
        "parent_evidence_ids", "bottleneck_hypothesis", "expected_metric_change",
        "falsification", "mechanism_family",
    ]
    if ablation_arm != "wall_only":
        req_causal.append("selected_skill_strategy")

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "inspect_hardware_and_parent",
                "description": (
                    "Read target-shape parent TileLang MMAC source, live same-card parent baseline & hardware health card "
                    "(scoped to the active ablation arm), budgets, registered evidence_ids, and Skill guidance."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
    ]
    if ablation_arm != "wall_only":
        tools.append({
            "type": "function",
            "function": {
                "name": "estimate_mmac_config",
                "description": (
                    "Zero-GPU pre-launch hardware resource estimator for BW1000 (gfx936: 80 CU, Wave64, 64 KiB LDS/block, no AGPR). "
                    "Evaluates candidate pure-TileLang (tile_m, tile_n, tile_k, threads, num_stages, swizzle) configs on the target shape before editing code."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "configs": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string"},
                                    "tile_m": {"type": "integer"},
                                    "tile_n": {"type": "integer"},
                                    "tile_k": {"type": "integer"},
                                    "threads": {"type": "integer"},
                                    "num_stages": {"type": "integer"},
                                    "swizzle": {"type": "boolean"},
                                },
                                "required": ["tile_m", "tile_n", "tile_k", "threads", "num_stages", "swizzle"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["configs"],
                    "additionalProperties": False,
                },
            },
        })
    tools.extend([
        {
            "type": "function",
            "function": {
                "name": "submit_mmac_candidate",
                "description": (
                    "Submit a complete pure-TileLang Python module defining build(m, k, n) using @T.prim_func and tilelang.compile(...). "
                    "Must include _GFX936_FP16_MMAC macro, preserve v_mmac, and pass target-shape + K%32!=0 tail + lifecycle correctness checks."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {**causal_props, "candidate_source": {"type": "string"}},
                    "required": [*req_causal, "candidate_source"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "patch_candidate_source",
                "description": (
                    "Apply surgical search/replace edits to 'parent' or a previous candidate_id (including a failed candidate during self-repair) "
                    "to produce a pure-TileLang MMAC candidate, then compile, verify correctness + v_mmac, and audit HIP/ISA."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **causal_props,
                        "base_candidate_id": {"type": "string", "description": "'parent' or a previous candidate ID like 'C1'"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "target": {"type": "string"},
                                    "replacement": {"type": "string"},
                                    "replace_all": {"type": "boolean"},
                                },
                                "required": ["target", "replacement"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [*req_causal, "base_candidate_id", "edits"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_paired_benchmark",
                "description": "Run same-card A/A calibration and 3 independent paired processes (screen, confirm-1, confirm-2) measuring full-call wall against parent_mmac and FP16 torch.mm on the target shape.",
                "parameters": {
                    "type": "object",
                    "properties": {"candidate_id": {"type": "string"}},
                    "required": ["candidate_id"],
                    "additionalProperties": False,
                },
            },
        },
    ])
    if ablation_arm != "wall_only":
        tools.append({
            "type": "function",
            "function": {
                "name": "profile_candidate",
                "description": "Run independent hipprof triple PMC (--pmc/--pmc-read/--pmc-write) on the target shape (m, k, n) for a valid candidate_id and return a compact parent-vs-candidate hardware diff card.",
                "parameters": {
                    "type": "object",
                    "properties": {"candidate_id": {"type": "string"}},
                    "required": ["candidate_id"],
                    "additionalProperties": False,
                },
            },
        })
    tools.append({
        "type": "function",
        "function": {
            "name": "finalize_decision",
            "description": "Finish the session by archiving a 3-window confirmed gain candidate or retaining parent after exhausting valid candidate budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["archive_candidate", "retain_parent"]},
                    "selected_candidate_id": {"type": "string"},
                    "stop_reason": {"type": "string"},
                },
                "required": ["action", "stop_reason"],
                "additionalProperties": False,
            },
        },
    })
    return tools


def _build_pure_source_system_prompt(target_sid: str, m: int, k: int, n: int, ablation_arm: str) -> str:
    if ablation_arm == "wall_only":
        return f"""You are a GPU operator optimization agent optimizing FP16->FP32->FP16 MatMul (C = A @ B) strictly in pure TileLang Python DSL (`@T.prim_func` + `tilelang.compile`).
Target shape: `{target_sid}` (`M={m}, K={k}, N={n}`).
Rules:
1. Call `inspect_hardware_and_parent` to read the parent TileLang MMAC source and target-shape wall time.
2. Implement optimizations strictly in pure TileLang (`submit_mmac_candidate` or `patch_candidate_source`). Keep `_GFX936_FP16_MMAC`, preserve `v_mmac`, and pass `K%32!=0` tail tests. Never use `torch.mm`, inline HIP C++, or hardcoded shape constants.
3. If compilation or correctness fails, read the returned error / coordinate mismatch diagnostic and repair via `patch_candidate_source` (up to 2 repairs per slot without consuming valid candidate budget).
4. For each valid candidate, call `run_paired_benchmark` (A/A + 3 independent windows). After exploring your budget or confirming a strong gain, call `finalize_decision`."""

    skill_note = (
        "Read the loaded BW1000 pure-TileLang MatMul Skill and select a targeted optimization strategy matching the measured hardware symptoms (e.g., 2-stage Split-K for underfilled narrow shapes, tile/block/WarpPolicy tuning for VGPR>128 or wave quantization, T.use_swizzle + make_swizzled_layout for L2/LDS bottlenecks, fast K-main + tail for odd K)."
        if ablation_arm == "hw_profile_skill"
        else "Analyze the measured hardware health card (grid/80 CU, VGPR/LDS/scratch, LDS bank conflict %, L1 stall %, L2 hit/amp, ISA wide-load/v_mmac counts) and design a targeted pure-TileLang optimization."
    )
    return f"""You are a hardware-guided BW1000 (`gfx936`: 80 CU, Wave64, 64 KiB LDS/block, NO independent AGPR, 128 VGPR residency cliff) pure-TileLang GPU operator optimization agent.
Task: Optimize FP16->FP32->FP16 MMAC MatMul (`C[m,n] = A[m,k] @ B[k,n]`) for target shape `{target_sid}` (`M={m}, K={k}, N={n}`) strictly by editing TileLang Python source (`@T.prim_func` + `tilelang.compile`).
Strict Rules:
- **100% Pure TileLang**: Never use `load_inline`, `cpp_extension`, inline `__global__` HIP C++, `torch.mm`/`torch.matmul`, or hardcoded test dimensions (e.g. `if m == 1024:`). Always keep `_GFX936_FP16_MMAC` and verify `v_mmac` is emitted.
- **Causal Chain Discipline**: Every submission must cite registered `parent_evidence_ids`, state the measured hardware bottleneck, name the chosen optimization strategy, explain the TileLang edit, and give the falsification condition.
- **Workflow**:
  1. Call `inspect_hardware_and_parent` to read the live target-shape hardware health card, parent TileLang source, TileLang MMAC quick-card, and Skill.
  2. {skill_note} Optionally sanity-check tile/LDS/CU fill via `estimate_mmac_config`.
  3. Implement the optimization directly in TileLang via `submit_mmac_candidate` or `patch_candidate_source` (keeping full generality and `K%32!=0` tail correctness).
  4. If compilation or correctness fails, use the returned error / first-bad-coordinate diagnostic to repair with `patch_candidate_source` (up to 2 repair turns per slot without consuming formal candidate budget).
  5. Once a candidate passes correctness, call `run_paired_benchmark` (A/A + 3 independent paired windows vs parent & torch.mm) AND `profile_candidate` (live target-shape triple PMC + `parent_vs_cand_diff`).
  6. Use `parent_vs_cand_diff` to guide C2 (switch strategy or refine TileLang structure) before calling `finalize_decision`."""


SYSTEM_PROMPT = """You are an autonomous BW1000 (gfx936, 80 CU, wave64, 64 KiB LDS/block, NO independent AGPR) GPU operator optimization agent.
Task: Optimize FP16->FP32->FP16 MMAC Matrix Multiplication across all active shapes in the suite, while keeping K%32!=0 tail shapes correct and preserving v_mmac instructions.
Monday HCU4 parent baselines:
- 1024^3: MMAC64=44.86 us (faster than MMAC128=51.16 us), torch.mm=16.47 us.
- 2048^3: MMAC128=183.82 us (faster than MMAC64=234.96 us), torch.mm=58.30 us.
- MMAC128 2048^3 PMC: VGPR=136, SGPR=32, AGPR=0 (v_mmac accumulates in VGPR), LDS=16 KiB, scratch=0, L1 stall=14.52%, LDS bank conflict=8.57%, L2 hit=90.74%.
Recommended Architecture-Guided Dual-Backend Workflow:
1. Call `inspect_hardware_and_parent` to read `gfx936_microarch_card`, parent baselines, PMC trace, and `parent_bottleneck_diagnosis`.
2. Call `estimate_mmac_config` to screen candidate configs BEFORE touching the GPU (respecting gfx936 VGPR residency steps <=64/<=128/<=256 and 64 KiB LDS/block).
3. Call `micro_sweep_mmac` on representative shapes (e.g., mid `M1_sq`/`M1024`, large `L1_sq`/`M2048`, and tall/narrow shapes if present) to benchmark BOTH `backend="tilelang"` (with `panel_size`, `warp_policy`, `k_pack`, `vec_epilogue=True`) AND `backend="hip_direct"` (XOR-swizzled `ds_read_b64` B_lds + 128-bit `uint4` C epilogue) directly on HCU4 (max 6 sweeps).
4. Call `compose_and_verify_dispatch` using the top measured `small_cfg` (for narrow/small shapes so they never fall back to oversized tiles), `mid_cfg`, and `large_cfg` (on whichever backend won `micro_sweep_mmac`). Inspect the returned `isa_summary` (VGPR/SGPR/AGPR, `ds_read_b64` vs `ds_read_u16`, `global_store_dwordx4` vs scalar C store, `isa_flags`).
5. Call `run_paired_benchmark` (anti-noise A/A + 3 independent windows vs parent & torch.mm) and `profile_candidate` (triple PMC + L2 read amplification + `parent_vs_candidate_diff`). Use the diff card to guide C2 if C1 has any regression or missed gain.
6. If promotion_eligible=True (3-window confirmed gain on >=1 shape and zero regressions), call `finalize_decision(action="archive_candidate", selected_candidate_id=...)`. Only call `retain_parent` after exhausting valid candidate budget."""


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module_from_path(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nearest_rank_p90(values: list[float]) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return float(ordered[idx])


def _classify_window(speedup: float, min_gain: float, rel_iqr: float, max_iqr: float = 0.10) -> str:
    if rel_iqr > max_iqr:
        return "unstable"
    if speedup >= 1.0 + min_gain:
        return "gain"
    if speedup <= 1.0 / (1.0 + min_gain):
        return "regression"
    return "tie"


def validate_mmac_proposal(
    parent_source: str,
    candidate_source: str,
    proposal: Mapping[str, Any],
    registered_evidence_ids: set[str],
    *,
    pure_tilelang: bool = False,
    ablation_arm: str = "hw_profile_skill",
) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    if not isinstance(proposal, Mapping):
        return False, ["proposal must be a mapping"], {}

    ev_ids = proposal.get("parent_evidence_ids")
    if not isinstance(ev_ids, list) or not ev_ids or not all(isinstance(x, str) and x.strip() for x in ev_ids):
        errors.append("parent_evidence_ids must be a non-empty list")
    else:
        unknown = [x for x in ev_ids if x not in registered_evidence_ids]
        if unknown:
            errors.append(f"unknown parent_evidence_ids: {unknown}")

    if pure_tilelang:
        errors.extend(validate_pure_source_causal_chain(proposal, ablation_arm=ablation_arm))
    else:
        for field in ("reversal_explanation", "bottleneck_hypothesis", "expected_metric_change", "falsification"):
            val = proposal.get(field)
            if not isinstance(val, str) or len(val.strip()) < 10:
                errors.append(f"missing or too-short required field '{field}'")

    mech = proposal.get("mechanism_family")
    if mech not in VALID_MMAC_MECHANISMS:
        errors.append(f"mechanism_family must be one of {sorted(VALID_MMAC_MECHANISMS)}, got {mech!r}")

    try:
        cand_tree = ast.parse(candidate_source, filename="candidate_mmac.py")
    except SyntaxError as exc:
        errors.append(f"candidate syntax error: {exc}")
        return False, errors, {}

    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in cand_tree.body):
        errors.append("candidate must define top-level function build(m, k, n)")

    if candidate_source.strip() == parent_source.strip():
        errors.append("candidate_source is identical to parent_source")

    errors.extend(_check_ast_safety(cand_tree, require_tail_guard=False))
    if pure_tilelang:
        errors.extend(check_pure_tilelang_boundary(candidate_source))

    info = {
        "mechanism_family": mech,
        "parent_evidence_ids": ev_ids if isinstance(ev_ids, list) else [],
        "source_sha256": hashlib.sha256(candidate_source.encode("utf-8")).hexdigest(),
    }
    return (len(errors) == 0), errors, info


def _run_correctness_gate(
    candidate_path: Path,
    shape_suite: str = "layered10",
    target_shape: str | None = None,
) -> dict[str, Any]:
    import torch

    mod = _load_module_from_path(candidate_path, f"mmac_cand_{int(time.time()*1000)}")
    checks: list[dict[str, Any]] = []
    hip_sources: dict[str, str] = {}
    atol, rtol = 5e-3, 5e-3
    active_shapes = _get_target_shapes(shape_suite, target_shape=target_shape)

    def _check_one(name: str, m: int, k: int, n: int, fn, seed: int) -> dict[str, Any] | None:
        torch.manual_seed(seed)
        a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1
        a_orig, b_orig = a.clone(), b.clone()
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        fn(a, b, c)
        torch.cuda.synchronize()
        ref = (a_orig.float() @ b_orig.float()).half()
        if tuple(c.shape) != (m, n) or c.dtype != torch.float16 or not c.is_contiguous():
            return {"case": name, "dims": [m, k, n], "pattern_hint": "invalid_output_shape_dtype_or_contiguity", "got_shape": list(c.shape)}
        if not torch.equal(a, a_orig) or not torch.equal(b, b_orig):
            return {"case": name, "dims": [m, k, n], "pattern_hint": "input_tensor_mutated"}
        if not torch.isfinite(c).all():
            return diagnose_tensor_mismatch(case_name=name, got_tensor=c, ref_tensor=ref, atol=atol, rtol=rtol, extra={"dims": [m, k, n]})
        err = (c.float() - ref.float()).abs()
        tol = atol + rtol * ref.float().abs()
        max_abs = float(err.max().item())
        if bool((err > tol).any().item()):
            return diagnose_tensor_mismatch(case_name=name, got_tensor=c, ref_tensor=ref, atol=atol, rtol=rtol, extra={"dims": [m, k, n]})
        checks.append({"case": name, "dims": [m, k, n], "passed": True, "max_abs_err": max_abs})
        return None

    for sid, m, k, n in active_shapes:
        fn = mod.build(m, k, n)
        hip_sources[sid] = extract_tilelang_hip_source(fn, mod)
        seeds = (2026,) if len(active_shapes) > 4 else (2026, 2027)
        for seed in seeds:
            fail = _check_one(f"{sid}_s{seed}", m, k, n, fn, seed)
            if fail is not None:
                return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    for sid, m, k, n in K_TAIL_SHAPES:
        fn = mod.build(m, k, n)
        hip_sources[sid] = extract_tilelang_hip_source(fn, mod)
        fail = _check_one(f"{sid}_non32k", m, k, n, fn, 2028)
        if fail is not None:
            return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    # Lifecycle check on 256x270x256
    fn_life = mod.build(256, 270, 256)
    a = torch.full((256, 270), 0.05, device="cuda", dtype=torch.float16)
    b = torch.full((270, 256), 0.05, device="cuda", dtype=torch.float16)
    c1 = torch.empty((256, 256), device="cuda", dtype=torch.float16)
    fn_life(a, b, c1)
    c1_snap = c1.clone()
    a.fill_(0.1)
    c2 = torch.empty((256, 256), device="cuda", dtype=torch.float16)
    fn_life(a, b, c2)
    torch.cuda.synchronize()
    if not torch.equal(c1, c1_snap):
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": {"case": "K270_lifecycle", "pattern_hint": "old_output_overwritten"}, "hip_sources": hip_sources}
    ref2 = (a.float() @ b.float()).half()
    life_err = float((c2.float() - ref2.float()).abs().max().item())
    if life_err > 5e-3:
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": diagnose_tensor_mismatch(case_name="K270_lifecycle", got_tensor=c2, ref_tensor=ref2, atol=5e-3, rtol=5e-3), "hip_sources": hip_sources}
    checks.append({"case": "K270_lifecycle", "dims": [256, 270, 256], "passed": True, "max_abs_err": life_err})

    return {
        "passed": True,
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "max_abs_err": max(c["max_abs_err"] for c in checks),
        "checks": checks,
        "hip_sources": hip_sources,
    }


def _time_pair_worker(
    parent_path: Path, cand_path: Path, mode: str, csv_path: Path, seed: int,
    shape_suite: str = "layered10", target_shape: str | None = None,
) -> dict[str, Any]:
    import torch

    p_mod = _load_module_from_path(parent_path, "parent_mmac_mod")
    c_mod = _load_module_from_path(cand_path, "cand_mmac_mod")

    rows_csv: list[dict[str, Any]] = []
    shapes_summary: dict[str, Any] = {}
    shapes = _get_target_shapes(shape_suite, target_shape=target_shape)

    for shape_id, m, k, n in shapes:
        flops = 2 * m * k * n
        warmup, groups, iters = (4, 5, 10) if flops >= 8_000_000_000 else (8, 5, 20)
        torch.manual_seed(seed)
        a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1
        p_fn = p_mod.build(m, k, n)
        c_fn = c_mod.build(m, k, n) if mode != "aa" else p_fn

        def call_parent():
            c = torch.empty((m, n), device="cuda", dtype=torch.float16)
            p_fn(a, b, c)
            return c

        def call_cand():
            c = torch.empty((m, n), device="cuda", dtype=torch.float16)
            c_fn(a, b, c)
            return c

        def call_torch():
            return torch.mm(a, b)

        def call_torch_thesis():
            return (a.float() @ b.float()).half()

        if mode in ("aa", "vs_parent"):
            ref_fn, ref_label = call_parent, "parent_mmac"
        elif mode == "vs_pytorch_thesis":
            ref_fn, ref_label = call_torch_thesis, "pytorch_thesis_fp32_ref"
        else:
            ref_fn, ref_label = call_torch, "pytorch"

        for _ in range(warmup):
            ref_fn()
            call_cand()
        torch.cuda.synchronize()

        ref_samples: list[float] = []
        cand_samples: list[float] = []
        for g in range(groups):
            order = [("ref", ref_fn, ref_samples), ("cand", call_cand, cand_samples)] if g % 2 == 0 else [("cand", call_cand, cand_samples), ("ref", ref_fn, ref_samples)]
            for role, fn, bucket in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
                us = (t1 - t0) / 1000.0 / iters
                bucket.append(us)
                rows_csv.append({
                    "mode": mode,
                    "shape_id": shape_id,
                    "m": m, "k": k, "n": n,
                    "group": g, "role": role,
                    "label": ref_label if role == "ref" else "candidate",
                    "mean_us": round(us, 6),
                })

        r_med = float(statistics.median(ref_samples))
        c_med = float(statistics.median(cand_samples))
        r_q = statistics.quantiles(ref_samples, n=4, method="inclusive")
        c_q = statistics.quantiles(cand_samples, n=4, method="inclusive")
        r_iqr = (r_q[2] - r_q[0]) / r_med
        c_iqr = (c_q[2] - c_q[0]) / c_med
        shapes_summary[shape_id] = {
            "ref_label": ref_label,
            "ref_median_us": r_med,
            "ref_p90_us": _nearest_rank_p90(ref_samples),
            "ref_rel_iqr": r_iqr,
            "cand_median_us": c_med,
            "cand_p90_us": _nearest_rank_p90(cand_samples),
            "cand_rel_iqr": c_iqr,
            "speedup": r_med / c_med,
        }

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "shape_id", "m", "k", "n", "group", "role", "label", "mean_us"])
        w.writeheader()
        w.writerows(rows_csv)
    return {"mode": mode, "seed": seed, "csv": str(csv_path), "shapes": shapes_summary}


def _sweep_worker(parent_path: Path, spec_path: Path) -> dict[str, Any]:
    import torch

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shape_id = str(spec["shape_id"])
    m, k, n = int(spec["m"]), int(spec["k"]), int(spec["n"])
    entries = list(spec.get("entries") or [])

    parent_mod = _load_module_from_path(parent_path, "sweep_parent_mmac")
    p_fn = parent_mod.build(m, k, n)

    torch.manual_seed(2026)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1
    ref = torch.mm(a.float(), b.float()).to(torch.float16)

    def call_parent():
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        p_fn(a, b, c)
        return c

    warmup, groups, iters = 3, 5, 10
    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        label = str(entry.get("label") or f"cfg_{idx+1}")
        cfg = entry["cfg"]
        src_p = Path(entry["source_path"])
        item: dict[str, Any] = {
            "label": label,
            "cfg": cfg,
            "resource_estimate": entry.get("resource_estimate"),
        }
        try:
            c_mod = _load_module_from_path(src_p, f"sweep_cand_{idx}")
            c_fn = c_mod.build(m, k, n)
            hip_src = (
                c_fn.get_kernel_source()
                if hasattr(c_fn, "get_kernel_source")
                else str(getattr(c_mod, "HIP_SOURCE", "") or "")
            )
            audit = audit_compiled_hip(hip_src, claimed_mechanism="mmac_shape_dispatch")
            if audit.get("mmac_call_count", 0) == 0:
                item.update({"status": "rejected_missing_mmac", "mmac_call_count": 0})
                results.append(item)
                continue

            c_chk = torch.empty((m, n), device="cuda", dtype=torch.float16)
            c_fn(a, b, c_chk)
            torch.cuda.synchronize()
            max_err = float((c_chk.float() - ref.float()).abs().max().item())
            if not math.isfinite(max_err) or max_err > 0.1:
                item.update({"status": "correctness_failed", "max_abs_err": max_err})
                results.append(item)
                continue

            def call_cand():
                c = torch.empty((m, n), device="cuda", dtype=torch.float16)
                c_fn(a, b, c)
                return c

            for _ in range(warmup):
                call_parent()
                call_cand()
            torch.cuda.synchronize()

            p_samples: list[float] = []
            c_samples: list[float] = []
            for g in range(groups):
                order = [("p", call_parent, p_samples), ("c", call_cand, c_samples)] if g % 2 == 0 else [("c", call_cand, c_samples), ("p", call_parent, p_samples)]
                for _, fn, bucket in order:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter_ns()
                    for _ in range(iters):
                        fn()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter_ns()
                    bucket.append((t1 - t0) / 1000.0 / iters)

            p_med = float(statistics.median(p_samples))
            c_med = float(statistics.median(c_samples))
            item.update({
                "status": "ok",
                "max_abs_err": round(max_err, 6),
                "mmac_call_count": int(audit.get("mmac_call_count", 0)),
                "parent_median_us": round(p_med, 3),
                "cand_median_us": round(c_med, 3),
                "speedup_vs_parent": round(p_med / c_med, 4),
            })
        except Exception as exc:
            item.update({"status": "failed", "error": str(exc)[:300]})
        results.append(item)

    results.sort(key=lambda r: (r.get("status") == "ok", float(r.get("speedup_vs_parent") or 0.0)), reverse=True)
    return {"shape_id": shape_id, "m": m, "k": k, "n": n, "results": results}


def _profile_worker(cand_path: Path, size: int = 2048, *, m: int | None = None, k: int | None = None, n: int | None = None) -> int:
    import torch

    mm = m if m is not None else size
    kk = k if k is not None else size
    nn = n if n is not None else size
    mod = _load_module_from_path(cand_path, "prof_mmac")
    torch.manual_seed(2026)
    a = torch.randn((mm, kk), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((kk, nn), device="cuda", dtype=torch.float16) * 0.1
    fn = mod.build(mm, kk, nn)
    for _ in range(3):
        c = torch.empty((mm, nn), device="cuda", dtype=torch.float16)
        fn(a, b, c)
    torch.cuda.synchronize()
    iters = 10 if (2 * mm * kk * nn) >= 8_000_000_000 else 15
    for _ in range(iters):
        c = torch.empty((mm, nn), device="cuda", dtype=torch.float16)
        fn(a, b, c)
    torch.cuda.synchronize()
    return 0


def _parse_pmc_trace(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    blocks = path.read_text(encoding="utf-8", errors="ignore").split("kernel-name:")
    parsed: list[dict[str, str]] = []
    seen: set[str] = set()
    for b in blocks[1:]:
        first = b.splitlines()[0].strip().strip('"')
        if "distribution" in first or "Philox" in first or "elementwise" in first:
            continue
        fields = {"kernel_name": first}
        for line in b.splitlines()[1:]:
            m = re.match(r"^\s*([A-Za-z0-9 _-]+?)\s{2,}(.+?)\s*$", line)
            if m:
                fields[m.group(1).strip()] = m.group(2).strip()
        if first not in seen:
            seen.add(first)
            parsed.append(fields)
    return parsed


def _run_hipprof_for_candidate(
    script_path: Path,
    cand_path: Path,
    out_dir: Path,
    cid: str,
    cand_isa: dict[str, Any] | None = None,
    *,
    target_tuple: tuple[str, int, int, int] | None = None,
    parent_ref: dict[str, Any] | None = None,
    parent_isa: dict[str, Any] | None = None,
    pure_tilelang: bool = False,
) -> dict[str, Any]:
    prof_dir = out_dir / "profiles" / cid
    prof_dir.mkdir(parents=True, exist_ok=True)
    out_shapes: dict[str, Any] = {}
    if target_tuple is not None:
        sid, mm, kk, nn = target_tuple
        sdir = prof_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        logical_in = (mm * kk + kk * nn) * 2
        logical_out = mm * nn * 2
        triple = collect_triple_pmc(
            worker_cmd=[
                sys.executable, str(script_path),
                "--worker-profile", str(cand_path),
                "--profile-m", str(mm),
                "--profile-k", str(kk),
                "--profile-n", str(nn),
            ],
            out_dir=sdir,
            logical_input_bytes=logical_in,
            logical_output_bytes=logical_out,
        )
        cand_k = (triple.get("kernels") or [{}])[0]
        entry: dict[str, Any] = {
            "dims": {"m": mm, "k": kk, "n": nn},
            "pmc_compact": triple.get("kernels"),
            "raw_dir": triple.get("raw_dir"),
        }
        if cand_k and parent_ref:
            entry["parent_vs_cand_diff"] = diff_parent_vs_candidate(
                operator_kind="matmul",
                parent_metrics=parent_ref,
                cand_metrics=cand_k,
                parent_isa=parent_isa,
                cand_isa=cand_isa,
                pure_tilelang=pure_tilelang,
            )
        out_shapes[sid] = entry
        return {
            "candidate_id": cid,
            "shape_id": sid,
            "shapes": out_shapes,
            "pmc_compact": triple.get("kernels"),
            "parent_vs_cand_diff": entry.get("parent_vs_cand_diff"),
            "dynamic_unknown": triple.get("dynamic_unknown"),
        }

    parent_2048_ref = {
        "wall_us": 185.0, "kernel_us": 180.0, "grid_blocks": 256, "workgroup_size": 256,
        "vgpr": 136, "sgpr": 32, "lds_bytes": 16384, "scratch_bytes": 0,
        "lds_bank_conflict_pct": 8.57, "l1_stall_pct": 14.52, "l2_hit_pct": 90.74,
    }
    for size in (2048, 1024):
        sdir = prof_dir / f"M{size}"
        sdir.mkdir(parents=True, exist_ok=True)
        logical_in = 2 * size * size * 2   # A(size,size) + B(size,size) in FP16
        logical_out = size * size * 2      # C(size,size) in FP16
        triple = collect_triple_pmc(
            worker_cmd=[sys.executable, str(script_path), "--worker-profile", str(cand_path), "--profile-size", str(size)],
            out_dir=sdir,
            logical_input_bytes=logical_in,
            logical_output_bytes=logical_out,
        )
        cand_k = (triple.get("kernels") or [{}])[0]
        entry: dict[str, Any] = {
            "pmc_compact": triple.get("kernels"),
            "raw_dir": triple.get("raw_dir"),
        }
        if size == 2048 and cand_k:
            entry["parent_vs_cand_diff"] = diff_parent_vs_candidate(
                operator_kind="matmul",
                parent_metrics=parent_2048_ref,
                cand_metrics=cand_k,
                cand_isa=cand_isa,
            )
        out_shapes[f"M{size}"] = entry
    return {
        "candidate_id": cid,
        "shapes": out_shapes,
        "dynamic_unknown": {
            "measured_dram_bytes": None,
            "measured_occupancy": None,
            "per_reason_stall_breakdown": None,
        },
    }


def _call_model(
    *,
    model_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    ledger: dict[str, Any],
    step: int,
    tools_schema: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_url = model_cfg["base_url"].rstrip("/")
    url = base_url + "/chat/completions"
    cur_max_tokens = int(model_cfg.get("max_tokens", 8192))
    enable_thinking = bool(model_cfg.get("enable_thinking", True))
    base_thinking = int(model_cfg.get("thinking_token_budget", 2048))
    timeout = int(model_cfg.get("timeout_seconds", 600))

    def _check_admission():
        try:
            from agent import generation
            from agent.generation_verified import occupancy
            from optimization.jobs import device_slot
            parsed = urlsplit(base_url)
            endpoint = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
            key = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
            lock_dir = generation.RUNS / ".admission"
            lock_dir.mkdir(parents=True, exist_ok=True)
            with device_slot(lock_dir / f"{key}.lock", wait_seconds=30):
                return occupancy(endpoint)
        except Exception:
            return {"waiting": 0}

    for attempt in range(1, 5):
        occ = _check_admission()
        if int(occ.get("waiting", 0) or 0) > 0:
            ledger["anomalies"].append({"step": step, "type": "admission_wait", "waiting": occ.get("waiting")})
            time.sleep(min(10, 2 * attempt))
            continue

        req_body: dict[str, Any] = {
            "model": model_cfg["name"],
            "messages": messages,
            "max_tokens": cur_max_tokens,
            "temperature": float(model_cfg.get("temperature", 0.3)),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "tools": tools_schema if tools_schema is not None else TOOL_SCHEMAS,
            "tool_choice": "auto",
        }
        if enable_thinking:
            t_budget = min(max(base_thinking, cur_max_tokens // 4), cur_max_tokens - 2048)
            if t_budget > 0:
                req_body["thinking_token_budget"] = t_budget

        headers = {"Content-Type": "application/json"}
        if os.environ.get("HLK_MODEL_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["HLK_MODEL_API_KEY"]

        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=json.dumps(req_body, ensure_ascii=False).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read(4 * 1024 * 1024))
        except Exception as exc:
            ledger["anomalies"].append({"step": step, "attempt": attempt, "type": "transport_error", "error": str(exc)})
            if attempt < 4:
                time.sleep(min(8, 2 * attempt))
                continue
            raise
        elapsed = time.time() - t0
        choice = (raw.get("choices") or [{}])[0]
        finish = str(choice.get("finish_reason") or "unknown")
        usage = raw.get("usage") or {}
        ledger["model_calls"].append({
            "step": step,
            "attempt": attempt,
            "max_tokens": cur_max_tokens,
            "finish_reason": finish,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "elapsed_sec": round(elapsed, 3),
            "response_id": raw.get("id"),
        })
        if finish == "length" and cur_max_tokens < 32768 and attempt < 4:
            ledger["anomalies"].append({"step": step, "attempt": attempt, "type": "length_truncation", "old_max": cur_max_tokens})
            cur_max_tokens = min(32768, cur_max_tokens * 2)
            continue
        return choice.get("message") or {}
    raise RuntimeError("Exhausted model retries")


def _load_skill_bundle(skill_dir: Path) -> dict[str, Any]:
    files = {}
    hasher = hashlib.sha256()
    for p in (skill_dir / "SKILL.md", skill_dir / "references" / "matmul.md"):
        if p.is_file():
            rel = p.relative_to(skill_dir).as_posix()
            h = _sha256_file(p)
            files[rel] = {"sha256": h, "text": p.read_text(encoding="utf-8")}
            hasher.update(f"{rel}:{h}\n".encode("utf-8"))
    return {
        "skill_dir": str(skill_dir),
        "files": {k: v["sha256"] for k, v in files.items()},
        "bundle_sha256": hasher.hexdigest(),
        "combined_text": "\n\n---\n\n".join(v["text"] for v in files.values()),
    }


def run_session(
    *,
    out_dir: Path,
    skill_dir: Path,
    hardware_dir: Path,
    repo_root: Path,
    max_candidates: int = 2,
    max_turns: int = 24,
    self_check: bool = False,
    shape_suite: str = "layered10",
    session_mode: str = "legacy",
    target_shape: str | None = None,
    ablation_arm: str = "hw_profile_skill",
) -> dict[str, Any]:
    is_pure = session_mode == "pure_source"
    if is_pure and not target_shape:
        target_shape = _get_target_shapes(shape_suite)[0][0]
    active_shapes = _get_target_shapes(shape_suite, target_shape=target_shape if is_pure else None)
    target_sid, target_m, target_k, target_n = active_shapes[0]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from runner.device import verify_assigned_device

    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = verify_assigned_device()
    parent_path = HARNESS_DIR / "parent_mmac.py"
    parent_source = parent_path.read_text(encoding="utf-8")
    script_path = Path(__file__).resolve()

    skill_bundle = _load_skill_bundle(skill_dir)
    _save_json(out / "skill_manifest.json", {
        "skill_dir": skill_bundle["skill_dir"],
        "files": skill_bundle["files"],
        "bundle_sha256": skill_bundle["bundle_sha256"],
    })

    hw_env = json.loads((hardware_dir / "environment.json").read_text(encoding="utf-8"))
    mon_base = json.loads((hardware_dir / "parent_baselines_monday.json").read_text(encoding="utf-8"))
    pmc_mmac_path = hardware_dir / "raw_records" / "hipprof_mmac128_2048_pmc_trace.txt"
    pmc_mmac_summary = _parse_pmc_trace(pmc_mmac_path)
    mmac_baselines = [r for r in mon_base["records"] if r["task_key"] == "matmul_mmac_fp16"]

    registered_evidence_ids = {
        "monday_environment",
        "monday_hardware_snapshot",
        "monday_parent_baselines",
        "pmc_mmac128_2048",
        "parent_source_mmac",
    }
    if is_pure:
        registered_evidence_ids.add(f"parent_profile_{target_sid}" if ablation_arm != "wall_only" else f"parent_wall_{target_sid}")

    if self_check:
        gate = _run_correctness_gate(parent_path, shape_suite, target_shape=target_sid if is_pure else None)
        audits = {sid: audit_compiled_hip(src, claimed_mechanism="mmac_shape_dispatch") for sid, src in gate["hip_sources"].items()}
        aa = _time_pair_worker(parent_path, parent_path, "aa", out / "self_check_aa.csv", 2026, shape_suite, target_shape=target_sid if is_pure else None)
        res = {
            "mode": "self_check",
            "session_mode": session_mode,
            "target_shape": target_sid if is_pure else None,
            "pci_bus_id": dev["pci_bus_id"],
            "skill_bundle_sha256": skill_bundle["bundle_sha256"],
            "parent_correctness": {"passed": gate["passed"], "checks": gate["checks_passed"], "max_abs_err": gate["max_abs_err"]},
            "hip_audits": audits,
            "aa_shapes": aa["shapes"],
        }
        _save_json(out / "self_check.json", res)
        return res

    model_cfg = {
        "name": os.environ.get("HLK_MODEL_NAME", "Qwen3.8-Flash-Next"),
        "base_url": os.environ.get("HLK_MODEL_BASE_URL", "http://62.234.219.72:8003/v1"),
        "max_tokens": 8192,
        "temperature": 0.3,
        "enable_thinking": True,
        "thinking_token_budget": 2048,
        "timeout_seconds": 600,
    }
    ledger: dict[str, Any] = {
        "model": model_cfg["name"],
        "pci_bus_id": dev["pci_bus_id"],
        "session_mode": session_mode,
        "target_shape": target_sid if is_pure else None,
        "ablation_arm": ablation_arm if is_pure else None,
        "skill_bundle_sha256": skill_bundle["bundle_sha256"],
        "model_calls": [],
        "tool_calls": [],
        "anomalies": [],
    }
    candidates: dict[str, dict[str, Any]] = {}
    seen_device_keys: dict[str, str] = {}
    aa_cache: dict[str, Any] | None = None
    parent_live_cache: dict[str, Any] | None = None
    repairs_in_current_slot = 0
    max_repairs_per_slot = 2
    sweep_count = 0
    sweep_records: list[dict[str, Any]] = []
    finished = False
    final_decision: dict[str, Any] | None = None

    active_tools_schema = _get_pure_source_tool_schemas(ablation_arm) if is_pure else TOOL_SCHEMAS
    shapes_desc = ", ".join(f"{sid}({m}x{k}x{n})" for sid, m, k, n in active_shapes)
    if is_pure:
        sys_prompt = _build_pure_source_system_prompt(target_sid, target_m, target_k, target_n, ablation_arm)
        user_prompt = (
            f"Begin pure-TileLang MMAC FP16->FP32->FP16 optimization on BW1000 ({dev['pci_bus_id']}) for target shape "
            f"{target_sid} (M={target_m}, K={target_k}, N={target_n}), ablation_arm='{ablation_arm}'. "
            f"Budget: at most {max_candidates} valid pure-TileLang candidates (with up to {max_repairs_per_slot} syntax/correctness repair turns per slot). "
            "Start by calling inspect_hardware_and_parent."
        )
    else:
        sys_prompt = SYSTEM_PROMPT
        user_prompt = (
            f"Begin the Week 5 MMAC FP16->FP32->FP16 optimization session on BW1000 HCU4 (0000:86:00.0) using shape_suite='{shape_suite}'. "
            f"Active benchmark shapes ({len(active_shapes)} total — 2 small, 4 medium, 4 large, mixing square and wide/tall narrow): {shapes_desc}, plus K%32!=0 tail checks (270, 530, 1040). "
            f"Budget: at most {max_candidates} valid candidates and 6 micro-sweeps. Start by calling inspect_hardware_and_parent."
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    def _run_subprocess_timing(cand_p: Path, mode: str, csv_p: Path, seed: int) -> dict[str, Any]:
        res_json = csv_p.with_suffix(".json")
        cmd = [
            sys.executable, str(script_path),
            "--worker-time",
            "--shape-suite", shape_suite,
            "--parent-path", str(parent_path),
            "--cand-path", str(cand_p),
            "--mode", mode,
            "--csv", str(csv_p),
            "--out-json", str(res_json),
            "--seed", str(seed),
        ]
        if is_pure:
            cmd.extend(["--target-shape", target_sid])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if p.returncode != 0 or not res_json.is_file():
            raise RuntimeError(f"timing worker failed ({mode}, rc={p.returncode}): {(p.stderr or p.stdout)[-500:]}")
        return json.loads(res_json.read_text(encoding="utf-8"))

    def _ensure_parent_live_profile() -> dict[str, Any]:
        nonlocal parent_live_cache
        if parent_live_cache is not None:
            return parent_live_cache
        p_dir = out / "parent_live"
        p_dir.mkdir(parents=True, exist_ok=True)
        wt = _run_subprocess_timing(parent_path, "vs_pytorch", p_dir / "parent_vs_pytorch.csv", 2026)
        s_timing = wt["shapes"][target_sid]
        parent_wall_us = float(s_timing["cand_median_us"])
        pytorch_wall_us = float(s_timing["ref_median_us"])

        pmc_k: dict[str, Any] | None = None
        parent_hip_audit: dict[str, Any] | None = None
        parent_isa: dict[str, Any] | None = None
        if ablation_arm != "wall_only":
            p_gate_json = p_dir / "parent_gate.json"
            g_cmd = [
                sys.executable, str(script_path),
                "--worker-gate", str(parent_path),
                "--shape-suite", shape_suite,
                "--target-shape", target_sid,
                "--out-json", str(p_gate_json),
            ]
            subprocess.run(g_cmd, capture_output=True, text=True, timeout=480, check=False)
            if p_gate_json.is_file():
                pg = json.loads(p_gate_json.read_text(encoding="utf-8"))
                p_hip = (pg.get("hip_sources") or {}).get(target_sid) or ""
                if p_hip:
                    (p_dir / "parent_compiled.hip").write_text(p_hip, encoding="utf-8")
                    parent_hip_audit = audit_compiled_hip(p_hip)
                    parent_isa = compile_and_analyze_hip_isa(
                        p_hip,
                        operator_kind="matmul",
                        include_dirs=[str(repo_root / "third_party" / "tilelang-hygon" / "src")],
                        save_asm_path=p_dir / "parent_compiled.s",
                    )
                    p_fp = compute_compiled_fingerprint(
                        "\n".join(f"### {k}\n{v}" for k, v in sorted((pg.get("hip_sources") or {}).items())),
                        {"shapes": [target_sid]},
                        parent_source,
                    )
                    seen_device_keys[p_fp["combined_device_key"]] = "parent"
            p_prof = _run_hipprof_for_candidate(
                script_path, parent_path, out, "parent_live",
                cand_isa=parent_isa,
                target_tuple=(target_sid, target_m, target_k, target_n),
                pure_tilelang=True,
            )
            pmc_k = (p_prof.get("pmc_compact") or [None])[0]
            if pmc_k is not None:
                pmc_k = dict(pmc_k, wall_us=round(parent_wall_us, 3))

        health_card = build_per_shape_health_card(
            operator_kind="matmul",
            shape_id=target_sid,
            dims={"m": target_m, "k": target_k, "n": target_n},
            parent_wall_us=parent_wall_us,
            pytorch_wall_us=pytorch_wall_us,
            pmc_kernel=pmc_k,
            hip_audit=parent_hip_audit,
            isa_summary=parent_isa,
            ablation_arm=ablation_arm,
        )
        parent_live_cache = {
            "health_card": health_card,
            "pmc_kernel": pmc_k,
            "isa_summary": parent_isa,
            "hip_audit": parent_hip_audit,
        }
        _save_json(out / "parent_health_card.json", health_card)
        return parent_live_cache

    def _register_and_verify_candidate(cand_src: str, proposal_meta: dict[str, Any]) -> dict[str, Any]:
        nonlocal repairs_in_current_slot
        valid_count = len([c for c in candidates.values() if c.get("valid")])
        if valid_count >= max_candidates:
            return {"status": "rejected_budget", "error": f"Already reached max_valid_candidates={max_candidates}"}
        if is_pure and repairs_in_current_slot >= max_repairs_per_slot + 1:
            return {
                "status": "rejected_repair_limit",
                "error": (
                    f"Exceeded {max_repairs_per_slot} self-repair attempts for current candidate slot. "
                    "Submit a fresh distinct optimization approach from 'parent' or finalize."
                ),
            }
        ok, errs, _ = validate_mmac_proposal(
            parent_source, cand_src, proposal_meta, registered_evidence_ids,
            pure_tilelang=is_pure,
            ablation_arm=ablation_arm,
        )
        cid = f"C{len(candidates) + 1}"
        c_dir = out / "candidates" / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        cand_file = c_dir / "candidate.py"
        cand_file.write_text(cand_src, encoding="utf-8")
        diff_txt = "".join(difflib.unified_diff(
            parent_source.splitlines(True), cand_src.splitlines(True),
            fromfile="a/parent_mmac.py", tofile=f"b/{cid}.py"
        ))
        (c_dir / "proposal.diff").write_text(diff_txt, encoding="utf-8")
        _save_json(c_dir / "proposal.json", {k: v for k, v in proposal_meta.items() if k != "candidate_source"})
        if not ok:
            repairs_in_current_slot += 1
            candidates[cid] = {"candidate_id": cid, "valid": False, "path": str(cand_file), "stage": "preflight", "errors": errs, "repair_attempt": repairs_in_current_slot}
            return {
                "candidate_id": cid,
                "status": "preflight_rejected",
                "errors": errs,
                "repairs_remaining": max(0, max_repairs_per_slot + 1 - repairs_in_current_slot) if is_pure else None,
            }

        gate_json = c_dir / "correctness.json"
        cmd = [sys.executable, str(script_path), "--worker-gate", str(cand_file), "--shape-suite", shape_suite, "--out-json", str(gate_json)]
        if is_pure:
            cmd.extend(["--target-shape", target_sid])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=480, check=False)
        if p.returncode != 0 or not gate_json.is_file():
            repairs_in_current_slot += 1
            err_tail = (p.stderr or p.stdout or "")[-2000:]
            candidates[cid] = {"candidate_id": cid, "valid": False, "path": str(cand_file), "stage": "compile_or_runtime", "error": err_tail, "repair_attempt": repairs_in_current_slot}
            return {
                "candidate_id": cid,
                "status": "compile_or_correctness_failed",
                "error_tail": err_tail,
                "repair_hint": f"Use patch_candidate_source(base_candidate_id='{cid}', edits=[...]) to fix the error.",
                "repairs_remaining": max(0, max_repairs_per_slot + 1 - repairs_in_current_slot) if is_pure else None,
            }

        gate = json.loads(gate_json.read_text(encoding="utf-8"))
        if not gate.get("passed"):
            repairs_in_current_slot += 1
            fdiag = gate.get("failure_diagnostics") or {}
            candidates[cid] = {"candidate_id": cid, "valid": False, "path": str(cand_file), "stage": "numerical_mismatch", "failure_diagnostics": fdiag, "repair_attempt": repairs_in_current_slot}
            return {
                "candidate_id": cid,
                "status": "numerical_mismatch",
                "failure_diagnostics": fdiag,
                "repair_hint": f"Use patch_candidate_source(base_candidate_id='{cid}', edits=[...]) to fix the numerical bug.",
                "repairs_remaining": max(0, max_repairs_per_slot + 1 - repairs_in_current_slot) if is_pure else None,
            }
        hip_blob = "\n".join(f"### {k}\n{v}" for k, v in sorted((gate.get("hip_sources") or {}).items()))
        (c_dir / "compiled.hip").write_text(hip_blob, encoding="utf-8")
        hip_audit = {
            sid: audit_compiled_hip(hsrc, claimed_mechanism=proposal_meta.get("mechanism_family"))
            for sid, hsrc in sorted((gate.get("hip_sources") or {}).items())
        }
        missing_mmac_shapes = [sid for sid, _, _, _ in active_shapes if hip_audit.get(sid, {}).get("mmac_call_count", 0) == 0]
        if missing_mmac_shapes:
            repairs_in_current_slot += 1
            candidates[cid] = {"candidate_id": cid, "valid": False, "path": str(cand_file), "stage": "missing_mmac", "missing_shapes": missing_mmac_shapes, "hip_audit": hip_audit}
            return {"candidate_id": cid, "status": "rejected_missing_mmac", "missing_shapes": missing_mmac_shapes, "hip_audit": hip_audit}

        rep_hip = (
            (gate.get("hip_sources") or {}).get(target_sid)
            or (gate.get("hip_sources") or {}).get("L1_sq")
            or (gate.get("hip_sources") or {}).get("M2048")
            or next(iter((gate.get("hip_sources") or {}).values()), "")
        )
        isa_summary = compile_and_analyze_hip_isa(
            rep_hip,
            operator_kind="matmul",
            include_dirs=[str(repo_root / "third_party" / "tilelang-hygon" / "src")],
            save_asm_path=c_dir / "compiled.s",
        )
        fp = compute_compiled_fingerprint(hip_blob, {"shapes": [s[0] for s in active_shapes]}, cand_src)
        dup_of = seen_device_keys.get(fp["combined_device_key"])
        if dup_of:
            repairs_in_current_slot += 1
            candidates[cid] = {"candidate_id": cid, "valid": False, "path": str(cand_file), "stage": "duplicate_device_code", "duplicate_of": dup_of, "fingerprint": fp}
            return {"candidate_id": cid, "status": "duplicate_device_code", "duplicate_of": dup_of, "fingerprint": fp}
        seen_device_keys[fp["combined_device_key"]] = cid
        repairs_in_current_slot = 0

        candidates[cid] = {
            "candidate_id": cid,
            "valid": True,
            "path": str(cand_file),
            "mechanism_family": proposal_meta.get("mechanism_family"),
            "selected_skill_strategy": proposal_meta.get("selected_skill_strategy"),
            "parent_evidence_ids": proposal_meta.get("parent_evidence_ids"),
            "reversal_explanation": proposal_meta.get("reversal_explanation"),
            "bottleneck_hypothesis": proposal_meta.get("bottleneck_hypothesis"),
            "expected_metric_change": proposal_meta.get("expected_metric_change"),
            "falsification": proposal_meta.get("falsification"),
            "composed_dispatch": proposal_meta.get("composed_dispatch"),
            "correctness": {"passed": True, "checks_passed": gate["checks_passed"], "max_abs_err": gate["max_abs_err"]},
            "fingerprint": fp,
            "hip_audit": hip_audit,
            "isa_summary": isa_summary,
            "paired_benchmark": None,
            "profile": None,
        }
        res_out: dict[str, Any] = {
            "candidate_id": cid,
            "status": "correctness_passed",
            "checks_passed": gate["checks_passed"],
            "max_abs_err": gate["max_abs_err"],
            "fingerprint": fp,
            "valid_candidates_used": len([c for c in candidates.values() if c.get("valid")]),
            "valid_candidates_budget": max_candidates,
        }
        if not (is_pure and ablation_arm == "wall_only"):
            res_out["hip_audit"] = hip_audit
            res_out["isa_summary"] = isa_summary
        return res_out

    def _handle_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal aa_cache, finished, final_decision, sweep_count
        t0 = time.time()
        try:
            if name == "inspect_hardware_and_parent":
                if is_pure:
                    p_live = _ensure_parent_live_profile()
                    payload: dict[str, Any] = {
                        "pci_bus_id": dev["pci_bus_id"],
                        "session_mode": session_mode,
                        "ablation_arm": ablation_arm,
                        "target_shape": {"shape_id": target_sid, "m": target_m, "k": target_k, "n": target_n},
                        "registered_evidence_ids": sorted(registered_evidence_ids),
                        "budgets": {
                            "max_valid_candidates": max_candidates,
                            "used_valid_candidates": len([c for c in candidates.values() if c.get("valid")]),
                            "max_repairs_per_slot": max_repairs_per_slot,
                        },
                        "target_shape_health_card": p_live["health_card"],
                        "parent_source": parent_source,
                        "mmac_cheatsheet": MMAC_CHEATSHEET,
                    }
                    if ablation_arm != "wall_only":
                        payload["hardware"] = hw_env["device"]
                        payload["gfx936_microarch_card"] = get_compact_microarch_card()
                    if ablation_arm == "hw_profile_skill":
                        payload["skill_bundle_sha256"] = skill_bundle["bundle_sha256"]
                        payload["skill_guidance"] = skill_bundle["combined_text"]
                    return payload

                parent_diag = analyze_kernel_bottleneck(
                    operator_kind="matmul",
                    wall_us=183.82,
                    kernel_us=180.0,
                    grid_blocks=256,
                    workgroup_size=256,
                    vgpr_count=136,
                    lds_bytes=16384,
                    scratch_bytes=0,
                    lds_bank_conflict_pct=8.57,
                    l1_stall_pct=14.52,
                    l2_hit_pct=90.74,
                    mmac_call_count=5,
                )
                return {
                    "pci_bus_id": dev["pci_bus_id"],
                    "shape_suite": shape_suite,
                    "active_shapes": [{"shape_id": sid, "m": m, "k": k, "n": n} for sid, m, k, n in active_shapes],
                    "registered_evidence_ids": sorted(registered_evidence_ids),
                    "budgets": {"max_valid_candidates": max_candidates, "used_valid_candidates": len([c for c in candidates.values() if c.get("valid")]), "max_micro_sweeps": 6, "used_micro_sweeps": sweep_count},
                    "hardware": hw_env["device"],
                    "gfx936_microarch_card": get_compact_microarch_card(),
                    "monday_mmac_baselines": mmac_baselines,
                    "pmc_mmac128_2048": pmc_mmac_summary,
                    "parent_bottleneck_diagnosis": parent_diag,
                    "parent_source": parent_source,
                    "mmac_cheatsheet": MMAC_CHEATSHEET,
                    "skill_bundle_sha256": skill_bundle["bundle_sha256"],
                    "skill_guidance": skill_bundle["combined_text"],
                }

            if name == "estimate_mmac_config":
                cfgs = args.get("configs") or []
                if not isinstance(cfgs, list) or not cfgs:
                    return {"status": "error", "error": "configs must be a non-empty list"}
                rows = []
                for idx, cfg in enumerate(cfgs[:12]):
                    label = str(cfg.get("label") or f"cfg_{idx+1}")
                    est_1024 = estimate_mmac_resources(
                        m=1024, k=1024, n=1024,
                        tile_m=int(cfg["tile_m"]), tile_n=int(cfg["tile_n"]), tile_k=int(cfg["tile_k"]),
                        threads=int(cfg["threads"]), num_stages=int(cfg["num_stages"]),
                    )
                    est_2048 = estimate_mmac_resources(
                        m=2048, k=2048, n=2048,
                        tile_m=int(cfg["tile_m"]), tile_n=int(cfg["tile_n"]), tile_k=int(cfg["tile_k"]),
                        threads=int(cfg["threads"]), num_stages=int(cfg["num_stages"]),
                    )
                    rows.append({
                        "label": label,
                        "cfg": cfg,
                        "M1024": est_1024,
                        "M2048": est_2048,
                    })
                return {"status": "ok", "estimates": rows}

            if name == "micro_sweep_mmac":
                if sweep_count >= 6:
                    return {"status": "rejected_budget", "error": "Already reached max_micro_sweeps=6"}
                shape_id = str(args.get("shape_id") or "")
                shape_map = {sid: (m, k, n) for sid, m, k, n in active_shapes}
                if shape_id not in shape_map:
                    return {"status": "error", "error": f"shape_id must be one of {sorted(shape_map)}"}
                m, k, n = shape_map[shape_id]
                cfgs = list(args.get("configs") or [])[:8]
                if not cfgs:
                    return {"status": "error", "error": "configs must be a non-empty list (<=8)"}

                sweep_count += 1
                s_dir = out / "sweeps" / f"S{sweep_count}_{shape_id}"
                s_dir.mkdir(parents=True, exist_ok=True)
                entries = []
                filtered_out = []
                for idx, cfg in enumerate(cfgs):
                    label = str(cfg.get("label") or f"{cfg['tile_m']}x{cfg['tile_n']}x{cfg['tile_k']}_t{cfg['threads']}_st{cfg['num_stages']}_sw{int(bool(cfg['swizzle']))}")
                    est = estimate_mmac_resources(
                        m=m, k=k, n=n,
                        tile_m=int(cfg["tile_m"]), tile_n=int(cfg["tile_n"]), tile_k=int(cfg["tile_k"]),
                        threads=int(cfg["threads"]), num_stages=int(cfg["num_stages"]),
                    )
                    if not est["feasible"]:
                        filtered_out.append({"label": label, "cfg": cfg, "status": "filtered_infeasible", "warnings": est["warnings"]})
                        continue
                    if str(cfg.get("backend") or "tilelang") == "hip_direct":
                        th = int(cfg["threads"])
                        waves = max(1, th // 64)
                        wm = int(cfg.get("warps_m") or (2 if waves >= 4 else 1))
                        wn = int(cfg.get("warps_n") or max(1, waves // wm))
                        hcfg = {
                            "tile_m": int(cfg["tile_m"]),
                            "tile_n": int(cfg["tile_n"]),
                            "tile_k": int(cfg["tile_k"]),
                            "warps_m": wm,
                            "warps_n": wn,
                            "panel_size": int(cfg.get("panel_size", 8)),
                            "reg_prefetch": bool(cfg.get("reg_prefetch", int(cfg.get("num_stages", 1)) >= 2)),
                        }
                        src = compose_hip_mmac_module_source(small_cfg=hcfg, mid_cfg=hcfg, large_cfg=hcfg)
                    else:
                        src = compose_mmac_source(small_cfg=cfg, mid_cfg=cfg, large_cfg=cfg)
                    src_p = s_dir / f"cfg_{idx+1}.py"
                    src_p.write_text(src, encoding="utf-8")
                    entries.append({"label": label, "cfg": cfg, "source_path": str(src_p), "resource_estimate": est})

                if not entries:
                    return {"status": "all_filtered_infeasible", "shape_id": shape_id, "filtered_out": filtered_out}

                spec_p = s_dir / "sweep_spec.json"
                out_p = s_dir / "sweep_results.json"
                _save_json(spec_p, {"shape_id": shape_id, "m": m, "k": k, "n": n, "entries": entries})
                cmd = [
                    sys.executable, str(script_path),
                    "--worker-sweep",
                    "--parent-path", str(parent_path),
                    "--sweep-spec", str(spec_p),
                    "--out-json", str(out_p),
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
                if p.returncode != 0 or not out_p.is_file():
                    return {"status": "sweep_worker_failed", "error_tail": (p.stderr or p.stdout or "")[-1500:]}
                res = json.loads(out_p.read_text(encoding="utf-8"))
                res["filtered_out"] = filtered_out
                res["sweep_id"] = f"S{sweep_count}_{shape_id}"
                sweep_records.append(res)
                return res

            if name == "compose_and_verify_dispatch":
                small_cfg = args.get("small_cfg")
                mid_cfg = args.get("mid_cfg")
                large_cfg = args.get("large_cfg")
                cu_thr = int(args.get("cu_threshold_blocks_128") or 80)
                backend = str(args.get("backend") or (large_cfg or {}).get("backend") or "tilelang")
                try:
                    if backend == "hip_direct":
                        def _to_hcfg(c):
                            th = int(c["threads"])
                            waves = max(1, th // 64)
                            wm = int(c.get("warps_m") or (2 if waves >= 4 else 1))
                            wn = int(c.get("warps_n") or max(1, waves // wm))
                            return {
                                "tile_m": int(c["tile_m"]),
                                "tile_n": int(c["tile_n"]),
                                "tile_k": int(c["tile_k"]),
                                "warps_m": wm,
                                "warps_n": wn,
                                "panel_size": int(c.get("panel_size", 8)),
                                "reg_prefetch": bool(c.get("reg_prefetch", int(c.get("num_stages", 1)) >= 2)),
                            }
                        cand_src = compose_hip_mmac_module_source(
                            small_cfg=_to_hcfg(small_cfg) if small_cfg else None,
                            mid_cfg=_to_hcfg(mid_cfg),
                            large_cfg=_to_hcfg(large_cfg),
                            cu_threshold_blocks_128=cu_thr,
                        )
                    elif backend == "hybrid":
                        cand_src = compose_hybrid_mmac_source(
                            small_cfg=small_cfg,
                            mid_cfg=mid_cfg,
                            large_cfg=large_cfg,
                            cu_threshold_blocks_128=cu_thr,
                        )
                    else:
                        cand_src = compose_mmac_source(
                            small_cfg=small_cfg,
                            mid_cfg=mid_cfg,
                            large_cfg=large_cfg,
                            cu_threshold_blocks_128=cu_thr,
                        )
                except Exception as exc:
                    return {"status": "compose_rejected", "error": str(exc)}
                proposal_meta = {
                    "parent_evidence_ids": args.get("parent_evidence_ids"),
                    "reversal_explanation": args.get("reversal_explanation"),
                    "bottleneck_hypothesis": args.get("bottleneck_hypothesis"),
                    "expected_metric_change": args.get("expected_metric_change"),
                    "falsification": args.get("falsification"),
                    "mechanism_family": "mmac_shape_dispatch",
                    "composed_dispatch": {
                        "backend": backend,
                        "small_cfg": small_cfg,
                        "mid_cfg": mid_cfg,
                        "large_cfg": large_cfg,
                        "cu_threshold_blocks_128": cu_thr,
                    },
                }
                return _register_and_verify_candidate(cand_src, proposal_meta)

            if name == "submit_mmac_candidate":
                return _register_and_verify_candidate(args.get("candidate_source", ""), dict(args))

            if name == "patch_candidate_source":
                base_id = str(args.get("base_candidate_id") or "parent")
                if base_id == "parent":
                    base_src = parent_source
                else:
                    base_rec = candidates.get(base_id)
                    if not base_rec or not base_rec.get("path") or not Path(base_rec["path"]).is_file():
                        return {"status": "patch_error", "error": f"Unknown base_candidate_id {base_id!r}"}
                    base_src = Path(base_rec["path"]).read_text(encoding="utf-8")
                ok_p, patched_src, p_errs = apply_source_patches(base_src, list(args.get("edits") or []))
                if not ok_p:
                    return {"status": "patch_failed", "errors": p_errs}
                meta = dict(args)
                meta["patched_from"] = base_id
                return _register_and_verify_candidate(patched_src, meta)

            if name == "run_paired_benchmark":
                cid = args.get("candidate_id", "")
                cand = candidates.get(cid)
                if not cand or not cand.get("valid"):
                    return {"status": "error", "error": f"candidate {cid!r} not found or invalid"}
                cand_p = Path(cand["path"])
                t_dir = out / "timing" / cid
                t_dir.mkdir(parents=True, exist_ok=True)
                if aa_cache is None:
                    try:
                        aa_cache = run_aa_with_stability_gate(
                            lambda att: _run_subprocess_timing(parent_path, "aa", t_dir / f"000_aa_parent_try{att}.csv", 2026 + att - 1),
                            max_aa_d=0.03,
                            max_rel_iqr=0.10,
                            max_attempts=3,
                            cooldown_sec=3.0,
                        )
                    except AAUnsafeError as exc:
                        return {"status": "aa_unstable_abort", "error": str(exc)}
                gate_g = aa_cache["gate_g"]

                windows_parent = []
                windows_torch = []
                windows_torch_thesis = []
                for idx, (wname, seed) in enumerate((("screen", 4001), ("confirm-1", 4002), ("confirm-2", 4003)), start=1):
                    wp = _run_subprocess_timing(cand_p, "vs_parent", t_dir / f"{idx:02d}_{wname}_vs_parent.csv", seed)
                    wt = _run_subprocess_timing(cand_p, "vs_pytorch", t_dir / f"{idx:02d}_{wname}_vs_pytorch.csv", seed)
                    wtt = _run_subprocess_timing(cand_p, "vs_pytorch_thesis", t_dir / f"{idx:02d}_{wname}_vs_pytorch_thesis.csv", seed)
                    for sid, sdata in wp["shapes"].items():
                        sdata["window_class"] = _classify_window(sdata["speedup"], gate_g, max(sdata["ref_rel_iqr"], sdata["cand_rel_iqr"]))
                    windows_parent.append({"window": wname, **wp})
                    windows_torch.append({"window": wname, **wt})
                    windows_torch_thesis.append({"window": wname, **wtt})

                per_shape_verdict = {}
                for sid, _, _, _ in active_shapes:
                    p_classes = [w["shapes"][sid]["window_class"] for w in windows_parent]
                    p_spds = [w["shapes"][sid]["speedup"] for w in windows_parent]
                    t_spds = [w["shapes"][sid]["speedup"] for w in windows_torch]
                    tt_spds = [w["shapes"][sid]["speedup"] for w in windows_torch_thesis]
                    p_meds = [w["shapes"][sid]["cand_median_us"] for w in windows_parent]
                    p_p90s = [w["shapes"][sid]["cand_p90_us"] for w in windows_parent]
                    ref_meds = [w["shapes"][sid]["ref_median_us"] for w in windows_parent]
                    consistent = p_classes[0] if len(set(p_classes)) == 1 else "mixed"
                    per_shape_verdict[sid] = {
                        "window_classes": p_classes,
                        "three_window_verdict": consistent,
                        "parent_over_cand_range": [round(min(p_spds), 4), round(max(p_spds), 4)],
                        "pytorch_thesis_ref_over_cand_range": [round(min(tt_spds), 4), round(max(tt_spds), 4)],
                        "pytorch_over_cand_range": [round(min(t_spds), 4), round(max(t_spds), 4)],
                        "parent_median_us_screen": round(ref_meds[0], 3),
                        "cand_median_us_screen": round(p_meds[0], 3),
                        "cand_p90_us_screen": round(p_p90s[0], 3),
                    }
                any_gain = any(v["three_window_verdict"] == "gain" for v in per_shape_verdict.values())
                any_reg = any(v["three_window_verdict"] == "regression" or "regression" in v["window_classes"] for v in per_shape_verdict.values())
                eligible = any_gain and not any_reg
                result = {
                    "candidate_id": cid,
                    "aa_calibration": aa_cache,
                    "per_shape": per_shape_verdict,
                    "promotion_eligible": eligible,
                    "windows_parent": windows_parent,
                    "windows_torch_thesis": windows_torch_thesis,
                    "windows_torch": windows_torch,
                }
                cand["paired_benchmark"] = result
                _save_json(t_dir / "paired_summary.json", result)
                return {
                    "candidate_id": cid,
                    "aa_gate_g": round(gate_g, 4),
                    "per_shape": per_shape_verdict,
                    "promotion_eligible": eligible,
                }

            if name == "profile_candidate":
                if is_pure and ablation_arm == "wall_only":
                    return {"status": "disabled_in_ablation_arm", "error": "profile_candidate is hidden in Arm A (wall_only)."}
                cid = args.get("candidate_id", "")
                cand = candidates.get(cid)
                if not cand or not cand.get("valid"):
                    return {"status": "error", "error": f"candidate {cid!r} not found or invalid"}
                if is_pure:
                    p_live = _ensure_parent_live_profile()
                    prof = _run_hipprof_for_candidate(
                        script_path, Path(cand["path"]), out, cid,
                        cand_isa=cand.get("isa_summary"),
                        target_tuple=(target_sid, target_m, target_k, target_n),
                        parent_ref=p_live.get("pmc_kernel"),
                        parent_isa=p_live.get("isa_summary"),
                        pure_tilelang=True,
                    )
                else:
                    prof = _run_hipprof_for_candidate(script_path, Path(cand["path"]), out, cid, cand_isa=cand.get("isa_summary"))
                cand["profile"] = prof
                return prof

            if name == "finalize_decision":
                action = args.get("action")
                sel = args.get("selected_candidate_id")
                stop_reason = args.get("stop_reason", "")
                valid_cands = [c for c in candidates.values() if c.get("valid")]
                if action == "retain_parent" and len(valid_cands) < max_candidates:
                    tried = sorted({str(c.get("mechanism_family")) for c in valid_cands})
                    return {
                        "status": "rejected_unused_budget",
                        "error": (
                            f"Only {len(valid_cands)}/{max_candidates} valid candidates tested (tried={tried}). "
                            "Submit a second distinct MMAC optimization candidate before retaining parent."
                        ),
                    }
                if action == "archive_candidate":
                    cand = candidates.get(sel or "")
                    if not cand or not cand.get("paired_benchmark") or not cand["paired_benchmark"].get("promotion_eligible"):
                        return {
                            "status": "rejected",
                            "error": "archive_candidate requires promotion_eligible=True (3-window gain on >=1 shape and zero regressions).",
                        }
                finished = True
                final_decision = {"action": action, "selected_candidate_id": sel, "stop_reason": stop_reason}
                return {"status": "finalized", **final_decision}

            return {"status": "error", "error": f"unknown tool: {name}"}
        finally:
            ledger["tool_calls"].append({"tool": name, "elapsed_sec": round(time.time() - t0, 3)})

    trajectory: list[dict[str, Any]] = []
    for step in range(1, max_turns + 1):
        msg = _call_model(
            model_cfg=model_cfg, messages=messages, ledger=ledger, step=step,
            tools_schema=active_tools_schema,
        )
        messages.append(msg)
        trajectory.append({"step": step, "assistant_content": msg.get("content"), "tool_calls": msg.get("tool_calls")})
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            if finished:
                break
            messages.append({"role": "user", "content": "Please continue using the registered tools or call finalize_decision to finish."})
            continue
        for tc in tcalls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                res = {"status": "format_error", "error": f"Invalid JSON arguments: {exc}"}
            else:
                res = _handle_tool(fn_name, parsed_args)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": json.dumps(res, ensure_ascii=False)})
            trajectory.append({"step": step, "tool_name": fn_name, "tool_result_summary": res if fn_name != "inspect_hardware_and_parent" else {"keys": list(res.keys())}})
        if finished:
            break

    total_tokens = sum(int(c.get("total_tokens") or 0) for c in ledger["model_calls"])
    total_model_sec = round(sum(float(c.get("elapsed_sec") or 0.0) for c in ledger["model_calls"]), 2)
    summary = {
        "schema_version": "week5-mmac-agent-v3-pure-source" if is_pure else "week5-mmac-agent-v2",
        "session_mode": session_mode,
        "target_shape": target_sid if is_pure else None,
        "ablation_arm": ablation_arm if is_pure else None,
        "shape_suite": shape_suite,
        "active_shapes": [{"shape_id": sid, "m": m, "k": k, "n": n} for sid, m, k, n in active_shapes],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pci_bus_id": dev["pci_bus_id"],
        "skill_dir": skill_bundle["skill_dir"],
        "skill_bundle_sha256": skill_bundle["bundle_sha256"],
        "skill_files": skill_bundle["files"],
        "max_valid_candidates": max_candidates,
        "sweeps": sweep_records,
        "candidates": candidates,
        "aa_calibration": aa_cache,
        "final_decision": final_decision,
        "cost": {
            "model_requests": len(ledger["model_calls"]),
            "tool_calls": len(ledger["tool_calls"]),
            "total_tokens": total_tokens,
            "model_wall_sec": total_model_sec,
            "anomalies": len(ledger["anomalies"]),
        },
    }
    _save_json(out / "model_ledger.json", ledger)
    _save_json(out / "trajectory.json", trajectory)
    _save_json(out / "run_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skill-dir", type=Path, default=None)
    parser.add_argument("--hardware-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path("/srv/shaowenjie-storage/hlk"))
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--shape-suite", type=str, default="layered10", choices=sorted(SHAPE_SUITES))
    parser.add_argument("--session-mode", type=str, default="legacy", choices=["legacy", "pure_source"])
    parser.add_argument("--target-shape", type=str, default=None)
    parser.add_argument("--ablation-arm", type=str, default="hw_profile_skill", choices=["hw_profile_skill", "hw_profile", "wall_only"])
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--worker-gate", type=Path, default=None)
    parser.add_argument("--worker-time", action="store_true")
    parser.add_argument("--worker-sweep", action="store_true")
    parser.add_argument("--sweep-spec", type=Path, default=None)
    parser.add_argument("--worker-profile", type=Path, default=None)
    parser.add_argument("--profile-size", type=int, default=2048)
    parser.add_argument("--profile-m", type=int, default=None)
    parser.add_argument("--profile-k", type=int, default=None)
    parser.add_argument("--profile-n", type=int, default=None)
    parser.add_argument("--parent-path", type=Path, default=None)
    parser.add_argument("--cand-path", type=Path, default=None)
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    if args.worker_gate is not None:
        try:
            res = _run_correctness_gate(args.worker_gate, args.shape_suite, target_shape=args.target_shape)
            _save_json(args.out_json, res)
            return 0
        except Exception:
            traceback.print_exc()
            return 1
    if args.worker_time:
        res = _time_pair_worker(args.parent_path, args.cand_path, args.mode, args.csv, args.seed, args.shape_suite, target_shape=args.target_shape)
        _save_json(args.out_json, res)
        return 0
    if args.worker_sweep:
        res = _sweep_worker(args.parent_path, args.sweep_spec)
        _save_json(args.out_json, res)
        return 0
    if args.worker_profile is not None:
        return _profile_worker(args.worker_profile, args.profile_size, m=args.profile_m, k=args.profile_k, n=args.profile_n)

    summary = run_session(
        out_dir=args.out,
        skill_dir=args.skill_dir,
        hardware_dir=args.hardware_dir,
        repo_root=args.repo_root,
        max_candidates=args.max_candidates,
        max_turns=args.max_turns,
        self_check=args.self_check,
        shape_suite=args.shape_suite,
        session_mode=args.session_mode,
        target_shape=args.target_shape,
        ablation_arm=args.ablation_arm,
    )
    print(json.dumps({
        "out": str(args.out),
        "pci_bus_id": summary.get("pci_bus_id"),
        "final_decision": summary.get("final_decision"),
        "cost": summary.get("cost"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
