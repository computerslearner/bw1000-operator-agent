"""Week 5 ReduceSum structural optimization Tool-Calling Harness (v5).

Supports parameterized --skill-dir so Tuesday (new Skill) and Friday (old Skill)
run with identical model, tools, parent source, visible hardware evidence, and budget.
"""
import argparse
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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

HARNESS_DIR = Path(__file__).resolve().parent
WEEK5_ROOT = HARNESS_DIR.parents[1]
for _p in (str(HARNESS_DIR), str(WEEK5_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from structural_validator import audit_compiled_hip, compute_compiled_fingerprint, validate_week5_proposal
from reduce_resource_estimator import estimate_reduce_resources
from reduce_composer import compose_reduce_source
from opt_engine.aa_guard import AAUnsafeError, run_aa_with_stability_gate
from opt_engine.bottleneck_analyzer import analyze_kernel_bottleneck, diff_parent_vs_candidate
from opt_engine.gfx936_microarch import get_compact_microarch_card
from opt_engine.hip_direct_backend import compose_hip_reduce_module_source
from opt_engine.isa_analyzer import compile_and_analyze_hip_isa
from opt_engine.pmc_collector import collect_triple_pmc
from opt_engine.pure_source_helpers import (
    apply_source_patches,
    build_per_shape_health_card,
    diagnose_tensor_mismatch,
    extract_tilelang_hip_source,
    validate_pure_source_causal_chain,
)

TILELANG_HYGON_CHEATSHEET = """TileLang-Hygon (0.1.12 / gfx936) Verified Syntax Quick-Card:
1. NEVER write `from __future__ import annotations` (breaks eager T.Tensor annotations).
2. Inside `for lane in T.Parallel(block):` (or `for i, j in T.Parallel(M, N):`), EVERY fragment subscript written MUST include ALL parallel loop variables (never omit `lane` or write constant slot `[0]`).
3. `T.reduce_sum(src, dst, dim=0)`: 1D `src(block,)` -> `dst(1,)`. For 2D `src(A, B)`, reducing `dim=0` outputs `(B,)`, NOT `(1,)`!
4. Single-reduce rule: merge multiple per-thread accumulators into ONE 1D `partial[lane]` BEFORE calling `T.reduce_sum(partial, total, dim=0)` ONCE (never invoke 2-3 separate AllReduces).
5. Always guard non-divisible columns (like 4097) with explicit `if column < n:`.
6. For MMAC FP16 on gfx936: include `_GFX936_FP16_MMAC` macro (`__builtin_hcu_mmac_f32_16x16x16_f16 -> __builtin_amdgcn_mmac_f32_16x16x16f16`), use `T.copy` + `T.gemm(left, right, acc)` + `T.Pipelined(k_tiles, num_stages=2)` + `T.annotate_layout({buf: tilelang.layout.make_swizzled_layout(buf)})`."""

SHAPE_SUITES = {
    "v1": [
        ("R05", 1, 4097),
        ("R06", 128, 4097),
        ("R07", 4, 16384),
    ],
    "layered10": [
        # 2 Small (square + narrow-odd)
        ("S1_sq", 256, 256),
        ("S2_narrow", 1, 4097),
        # 4 Medium (square + wide + med-odd + tall-narrow)
        ("M1_sq", 1024, 1024),
        ("M2_wide", 4, 16384),
        ("M3_med_odd", 128, 4097),
        ("M4_tall", 8192, 128),
        # 4 Large (square + wide + tall-narrow + large-odd)
        ("L1_sq", 4096, 4096),
        ("L2_wide", 256, 32768),
        ("L3_tall", 32768, 256),
        ("L4_odd", 1024, 16387),
    ],
}

TARGET_SHAPES = list(SHAPE_SUITES["layered10"])

GATE_SHAPES = [
    ("R01", 1, 33),
    ("R02", 16, 1003),
    ("R03", 64, 1024),
    ("R04", 256, 256),
    ("R05", 1, 4097),
    ("R06", 128, 4097),
    ("R07", 4, 16384),
    ("R08", 32, 8192),
    ("M4_tall", 8192, 128),
    ("L1_sq", 4096, 4096),
    ("L2_wide", 256, 32768),
    ("L3_tall", 32768, 256),
    ("L4_odd", 1024, 16387),
]


def _get_target_shapes(suite: str, target_shape: str | None = None) -> list[tuple[str, int, int]]:
    if suite not in SHAPE_SUITES:
        raise ValueError(f"Unknown shape_suite {suite!r}; expected one of {sorted(SHAPE_SUITES)}")
    shapes = list(SHAPE_SUITES[suite])
    if target_shape:
        for sid, m, n in shapes:
            if sid == target_shape:
                return [(sid, m, n)]
        for s_list in SHAPE_SUITES.values():
            for sid, m, n in s_list:
                if sid == target_shape:
                    return [(sid, m, n)]
        raise ValueError(f"Unknown target_shape {target_shape!r}")
    return shapes

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_hardware_and_parent",
            "description": "Read Monday BW1000 hardware snapshot, parent ReduceSum source, R05/R06/R07 wall+PyTorch+hipprof+PMC baselines, loaded Skill text, budgets, and registered evidence_ids.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_reduce_config",
            "description": "Zero-GPU pre-launch hardware resource estimator for BW1000 (gfx936: 80 CU, wave64, 64 KiB LDS/block) FP32 ReduceSum. Evaluates a list of candidate (strategy, threads, unroll, split_k) configs across R05 (1x4097), R06 (128x4097), and R07 (4x16384), returning grid blocks, wave count, CU fill ratio, LDS bytes, cross-wave sync flag, and launch-overhead warnings BEFORE touching the GPU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "configs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "strategy": {"type": "string", "enum": ["reg_unroll", "shared_vec", "two_stage_split", "hip_direct_vec4"]},
                                "threads": {"type": "integer"},
                                "unroll": {"type": "integer"},
                                "split_k": {"type": "integer"},
                            },
                            "required": ["strategy", "threads", "unroll"],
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
            "name": "micro_sweep_reduce",
            "description": "Fast deterministic hardware micro-sweep on HCU4 for any target shape_id in the active shape suite (e.g., S1_sq, S2_narrow, M1_sq, M2_wide, M3_med_odd, M4_tall, L1_sq, L2_wide, L3_tall, L4_odd). Pre-filters infeasible configs, compiles up to 8 configs, checks 1-seed correctness + compiled_hip_audit, and runs fast paired timing vs parent WITHOUT consuming formal candidate budget (max 6 sweeps per session).",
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
                                "strategy": {"type": "string", "enum": ["reg_unroll", "shared_vec", "two_stage_split", "hip_direct_vec4"]},
                                "threads": {"type": "integer"},
                                "unroll": {"type": "integer"},
                                "split_k": {"type": "integer"},
                            },
                            "required": ["strategy", "threads", "unroll"],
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
            "name": "compose_and_verify_reduce",
            "description": "Auto-compose a clean, non-hardcoded unified build(m, n, *, block=256, threads=128) module dispatching between low_m_cfg (m < cu_threshold_rows, e.g. R05/R07) and high_m_cfg (m >= cu_threshold_rows, e.g. R06), with scalar tail guards and single-AllReduce discipline. Runs full 20-check correctness gate + compiled_hip_audit and registers a formal candidate ready for 3-window run_paired_benchmark.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "bottleneck_hypothesis": {"type": "string"},
                    "expected_metric_change": {"type": "string"},
                    "falsification": {"type": "string"},
                    "mechanism_family": {
                        "type": "string",
                        "enum": ["multi_block_split", "register_wave_shuffle", "vectorized_load_aligned", "hybrid_structural"],
                    },
                    "low_m_cfg": {
                        "type": "object",
                        "properties": {
                            "strategy": {"type": "string", "enum": ["reg_unroll", "shared_vec", "two_stage_split", "hip_direct_vec4"]},
                            "threads": {"type": "integer"},
                            "unroll": {"type": "integer"},
                            "split_k": {"type": "integer"},
                        },
                        "required": ["strategy", "threads", "unroll"],
                        "additionalProperties": False,
                    },
                    "high_m_cfg": {
                        "type": "object",
                        "properties": {
                            "strategy": {"type": "string", "enum": ["reg_unroll", "shared_vec", "two_stage_split", "hip_direct_vec4"]},
                            "threads": {"type": "integer"},
                            "unroll": {"type": "integer"},
                            "split_k": {"type": "integer"},
                        },
                        "required": ["strategy", "threads", "unroll"],
                        "additionalProperties": False,
                    },
                    "short_col_cfg": {
                        "type": "object",
                        "description": "Optional config for short-column tall-narrow shapes (n <= 512, e.g. M4_tall 8192x128, L3_tall 32768x256); single-wave64 threads=64 avoids cross-wave barriers.",
                        "properties": {
                            "strategy": {"type": "string", "enum": ["hip_direct_vec4", "reg_unroll"]},
                            "threads": {"type": "integer"},
                            "unroll": {"type": "integer"},
                        },
                        "required": ["strategy", "threads", "unroll"],
                        "additionalProperties": False,
                    },
                    "high_m_long_cfg": {
                        "type": "object",
                        "description": "Optional config for large high-row wide-column shapes (m >= cu_threshold_rows and n >= 8192, e.g. L2_wide 256x32768, L4_odd 1024x16387).",
                        "properties": {
                            "strategy": {"type": "string", "enum": ["hip_direct_vec4", "reg_unroll"]},
                            "threads": {"type": "integer"},
                            "unroll": {"type": "integer"},
                        },
                        "required": ["strategy", "threads", "unroll"],
                        "additionalProperties": False,
                    },
                    "cu_threshold_rows": {"type": "integer"},
                },
                "required": [
                    "parent_evidence_ids",
                    "bottleneck_hypothesis",
                    "expected_metric_change",
                    "falsification",
                    "mechanism_family",
                    "low_m_cfg",
                    "high_m_cfg",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_structural_candidate",
            "description": "Submit a complete Python module defining build(m, n, *, block=256, threads=128) with a structural optimization (data movement, reduction hierarchy, or parallel mapping). Pre-validates evidence IDs, rejects thread/block-only changes, checks variable shadowing/same-slot writes/tail guards, compiles on HCU, runs 20 correctness checks, and checks compiled HIP fingerprint deduplication.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "bottleneck_hypothesis": {"type": "string"},
                    "expected_metric_change": {"type": "string"},
                    "falsification": {"type": "string"},
                    "mechanism_family": {
                        "type": "string",
                        "enum": ["multi_block_split", "register_wave_shuffle", "vectorized_load_aligned", "hybrid_structural"],
                    },
                    "candidate_source": {"type": "string"},
                },
                "required": [
                    "parent_evidence_ids",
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
            "description": "Run same-card A/A calibration and 3 independent paired processes (screen, confirm-1, confirm-2) measuring full-call wall (with normal output allocation) against both parent and PyTorch on R05, R06, and R07.",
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
            "description": "Run independent hipprof --hip-trace --stats and --pmc on R07 (4x16384) for a valid candidate_id to compare kernel time, launch count, VGPR/LDS/spill, and L1/L2 counters against full-call wall.",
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
            "description": "Finish the session by either archiving a 3-window confirmed gain candidate (zero regressions) or retaining the parent with an evidence-backed stop_reason.",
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
    """Build pure-TileLang tool schemas (zero micro_sweep / zero compose_and_verify shortcuts)."""
    mech_enum = ["multi_row_block", "multi_block_split", "register_wave_shuffle", "vectorized_load_aligned", "hybrid_structural"]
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
                    "Read target-shape parent TileLang source, live same-card parent baseline & hardware health card "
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
                "name": "estimate_reduce_config",
                "description": (
                    "Zero-GPU pre-launch hardware resource estimator for BW1000 (80 CU, Wave64, 64 KiB LDS/block). "
                    "Evaluates candidate pure-TileLang (strategy, threads, unroll, split_k) plans on the target shape before editing code."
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
                                    "strategy": {"type": "string", "enum": ["reg_unroll", "shared_vec", "two_stage_split"]},
                                    "threads": {"type": "integer"},
                                    "unroll": {"type": "integer"},
                                    "split_k": {"type": "integer"},
                                },
                                "required": ["strategy", "threads", "unroll"],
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
                "name": "submit_structural_candidate",
                "description": (
                    "Submit a complete pure-TileLang Python module defining build(m, n, *, block=256, threads=128) "
                    "using @T.prim_func and tilelang.compile(...). No inline HIP C++ or torch.sum fallback. "
                    "Runs AST safety, pure-TileLang checks, HCU compilation, full correctness gate (with coordinate diagnostics on failure), and compiled HIP/ISA audit."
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
                    "to produce a pure-TileLang candidate, then compile, verify correctness, and audit HIP/ISA."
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
                "description": "Run same-card A/A calibration and 3 independent paired processes (screen, confirm-1, confirm-2) measuring full-call wall against parent and PyTorch on the target shape.",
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
                "description": "Run independent hipprof --hip-trace --stats and triple PMC (--pmc/--pmc-read/--pmc-write) on the target shape for a valid candidate_id and return a compact parent-vs-candidate hardware diff card.",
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


def _build_pure_source_system_prompt(target_sid: str, m: int, n: int, ablation_arm: str) -> str:
    if ablation_arm == "wall_only":
        return f"""You are a GPU operator optimization agent optimizing FP32 ReduceSum (Y[m,1] = sum_j X[m,j]) strictly in pure TileLang Python DSL (`@T.prim_func` + `tilelang.compile`).
Target shape: `{target_sid}` (`{m}x{n}`).
Rules:
1. Call `inspect_hardware_and_parent` to read the parent TileLang source and target-shape wall time.
2. Propose genuine structural optimizations in pure TileLang (`submit_structural_candidate` or `patch_candidate_source`). Do NOT use inline HIP C++, `torch.sum`, or hardcoded test constants, and do NOT only change `threads`/`block` defaults.
3. If compilation or correctness fails, read the returned traceback / coordinate mismatch diagnostic and repair via `patch_candidate_source` (up to 2 repairs per slot without consuming valid candidate budget).
4. For each valid candidate, call `run_paired_benchmark` (A/A + 3 independent windows). After exploring your valid candidate budget (or confirming a strong gain), call `finalize_decision`."""

    skill_note = (
        "Read the loaded BW1000 pure-TileLang operator Skill and select a targeted optimization strategy matching the measured hardware symptoms."
        if ablation_arm == "hw_profile_skill"
        else "Analyze the measured hardware health card (grid/80 CU, VGPR/LDS/scratch, L1 stall, L2 hit/amp, ISA vector load ratio) and design a targeted pure-TileLang optimization."
    )
    return f"""You are a hardware-guided BW1000 (`gfx936`: 80 CU, Wave64, 64 KiB LDS/block, no independent AGPR) pure-TileLang GPU operator optimization agent.
Task: Optimize FP32 ReduceSum (row-wise sum `Y[m,1] = sum_j X[m,j]`) for target shape `{target_sid}` (`{m}x{n}`) strictly by editing TileLang Python source (`@T.prim_func` + `tilelang.compile`).
Strict Rules:
- **100% Pure TileLang**: Never use `load_inline`, `cpp_extension`, inline `__global__` HIP C++, `torch.sum`, or hardcoded test dimensions (e.g. `if n == 16384:`).
- **Causal Chain Discipline**: Every submission must cite registered `parent_evidence_ids`, state the measured hardware bottleneck, name the chosen optimization strategy, explain the TileLang code edit, and give the falsification condition.
- **Workflow**:
  1. Call `inspect_hardware_and_parent` to read the live target-shape hardware health card, parent TileLang source, TileLang syntax quick-card, and Skill.
  2. {skill_note} Optionally sanity-check grid/LDS via `estimate_reduce_config`.
  3. Implement the optimization directly in TileLang via `submit_structural_candidate` or `patch_candidate_source` (keeping full generality and `< n` tail guards for odd columns like `4097`).
  4. If compilation or correctness fails, use the returned error / first-bad-coordinate diagnostic to repair with `patch_candidate_source` (up to 2 repair turns per candidate slot without consuming formal candidate budget).
  5. Once a candidate passes correctness, call `run_paired_benchmark` (A/A + 3 independent paired windows) AND `profile_candidate` (live target-shape triple PMC + `parent_vs_cand_diff`).
  6. Use the `parent_vs_cand_diff` card to decide whether to iterate further in C2 (e.g. switch strategy or refine TileLang structure) before calling `finalize_decision`."""


SYSTEM_PROMPT = """You are an autonomous BW1000 (gfx936, 80 CU, wave64, 64 KiB LDS/block) GPU operator optimization agent.
Task: Perform structural optimization of FP32 ReduceSum (row-wise sum, Y[m,1] = sum_j X[m,j]) targeting R07 (4x16384), while checking side effects on R05 (1x4097) and R06 (128x4097).
Recommended Architecture-Guided Dual-Backend Workflow:
1. First call `inspect_hardware_and_parent` to read the frozen hardware snapshot, parent source, Monday baselines, PMC trace, automatic `parent_bottleneck_diagnosis`, and loaded operator Skill.
2. Check `parent_bottleneck_diagnosis`: when it flags `LAUNCH_OR_ALLOC_BOUND` and `COMPILER_VECTORIZATION_GAP` (TileLang emits `global_vec_loads=0` and heavy host wrapper overhead on <15 us kernels), prioritize the native **`hip_direct_vec4`** backend (16-byte alignment peeling + 128-bit `float4` global vector loads + `wave64 __shfl_xor` + zero-wrapper C++ binding) alongside TileLang baselines.
3. Call `estimate_reduce_config` then `micro_sweep_reduce` on R07, R06 (and R05) to measure up to 8 feasible configs per shape directly on HCU4 (across `hip_direct_vec4`, `reg_unroll`, `shared_vec`) WITHOUT consuming formal candidate budget (max 4 sweeps).
4. Pick the top measured winner for low-row shapes (`low_m_cfg`, m < cu_threshold_rows) and high-row shapes (`high_m_cfg`, m >= cu_threshold_rows), and call `compose_and_verify_reduce` to auto-generate a clean, non-hardcoded unified kernel and pass full 20-check correctness + compiled_hip_audit (`global_vec_load_count > 0`, `wave_shfl_count > 0`).
5. After a valid candidate passes correctness, call `run_paired_benchmark` (anti-noise A/A gate + 3 independent windows vs parent and PyTorch) and `profile_candidate` (R07 hipprof + PMC + bottleneck diagnosis). If promotion_eligible=True (3-window gain on >=1 shape and zero regressions), call `finalize_decision(action="archive_candidate", selected_candidate_id=...)`.
6. You have a budget of at most 2 valid formal candidates (and up to 4 micro-sweeps). Only call `retain_parent` if you exhausted all valid candidate budget with no promotion-eligible candidate."""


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


def _run_correctness_gate(candidate_path: Path, target_shape: str | None = None) -> dict[str, Any]:
    import torch

    mod = _load_module_from_path(candidate_path, f"cand_{candidate_path.stem}_{int(time.time()*1000)}")
    checks: list[dict[str, Any]] = []
    hip_sources: dict[str, str] = {}
    atol, rtol = 1e-3, 1e-5

    def _check_one(name: str, x: "torch.Tensor", fn) -> dict[str, Any] | None:
        x_orig = x.clone()
        y = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        fn(x, y)
        torch.cuda.synchronize()
        ref = torch.sum(x_orig, dim=-1, keepdim=True)
        if tuple(y.shape) != tuple(ref.shape) or y.dtype != torch.float32 or not y.is_contiguous():
            return {"case": name, "pattern_hint": "invalid_output_shape_dtype_or_contiguity", "got_shape": list(y.shape), "ref_shape": list(ref.shape)}
        if not torch.equal(x, x_orig):
            return {"case": name, "pattern_hint": "input_tensor_mutated"}
        if y.data_ptr() == x.data_ptr():
            return {"case": name, "pattern_hint": "output_aliases_input"}
        if not torch.isfinite(y).all():
            return diagnose_tensor_mismatch(case_name=name, got_tensor=y, ref_tensor=ref, atol=atol, rtol=rtol)
        err = (y - ref).abs()
        tol = atol + rtol * ref.abs()
        max_abs = float(err.max().item())
        if bool((err > tol).any().item()):
            return diagnose_tensor_mismatch(case_name=name, got_tensor=y, ref_tensor=ref, atol=atol, rtol=rtol)
        checks.append({"case": name, "passed": True, "max_abs_err": max_abs})
        return None

    built: dict[tuple[int, int], Any] = {}
    capture_ids = {"R05", "R06", "R07"}
    gate_list = list(GATE_SHAPES)
    if target_shape:
        capture_ids.add(target_shape)
        if all(sid != target_shape for sid, _, _ in gate_list):
            gate_list.extend(_get_target_shapes("layered10", target_shape))

    for shape_id, m, n in gate_list:
        fn = mod.build(m, n)
        built[(m, n)] = fn
        if shape_id in capture_ids:
            hip_sources[shape_id] = extract_tilelang_hip_source(fn, mod)
        for seed in (2026, 2027):
            torch.manual_seed(seed)
            x = torch.randn((m, n), device="cuda", dtype=torch.float32)
            fail = _check_one(f"{shape_id}_rand_s{seed}", x, fn)
            if fail is not None:
                return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    # Tail impulse on R06 (128x4097)
    x_tail = torch.zeros((128, 4097), device="cuda", dtype=torch.float32)
    x_tail[:, -1] = 7.5
    fail = _check_one("R06_tail_impulse", x_tail, built[(128, 4097)])
    if fail is not None:
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    # Cancellation on R07 (4x16384)
    x_cancel = torch.zeros((4, 16384), device="cuda", dtype=torch.float32)
    x_cancel[:, 0::2] = 100.0
    x_cancel[:, 1::2] = -100.0
    x_cancel[:, -1] += 3.25
    fail = _check_one("R07_cancellation", x_cancel, built[(4, 16384)])
    if fail is not None:
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    # All-zero on R05 (1x4097)
    fail = _check_one("R05_all_zero", torch.zeros((1, 4097), device="cuda", dtype=torch.float32), built[(1, 4097)])
    if fail is not None:
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": fail, "hip_sources": hip_sources}

    # Lifecycle check on R06: mutate input and verify fresh output & old output intact
    fn_r06 = built[(128, 4097)]
    x_life = torch.ones((128, 4097), device="cuda", dtype=torch.float32)
    y1 = torch.empty((128, 1), device="cuda", dtype=torch.float32)
    fn_r06(x_life, y1)
    y1_snap = y1.clone()
    x_life.fill_(2.0)
    y2 = torch.empty((128, 1), device="cuda", dtype=torch.float32)
    fn_r06(x_life, y2)
    torch.cuda.synchronize()
    if not torch.equal(y1, y1_snap):
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": {"case": "R06_lifecycle", "pattern_hint": "old_output_overwritten"}, "hip_sources": hip_sources}
    life_err = float((y2 - 8194.0).abs().max().item())
    if life_err > 1e-2:
        return {"passed": False, "checks_passed": len(checks), "failure_diagnostics": {"case": "R06_lifecycle", "pattern_hint": "updated_input_not_reflected", "max_abs_err": life_err}, "hip_sources": hip_sources}
    checks.append({"case": "R06_lifecycle", "passed": True, "max_abs_err": life_err})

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
    """Run one independent paired timing window in the current process."""
    import torch

    p_mod = _load_module_from_path(parent_path, "parent_mod")
    c_mod = _load_module_from_path(cand_path, "cand_mod")

    rows_csv: list[dict[str, Any]] = []
    shapes_summary: dict[str, Any] = {}
    shapes = _get_target_shapes(shape_suite, target_shape=target_shape)

    for shape_id, m, n in shapes:
        big = (m * n) >= 4_000_000
        warmup, groups, iters = (8, 5, 15) if big else (15, 5, 40)
        torch.manual_seed(seed)
        x = torch.randn((m, n), device="cuda", dtype=torch.float32)
        p_fn = p_mod.build(m, n)
        c_fn = c_mod.build(m, n) if mode != "aa" else p_fn

        def call_parent():
            y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            p_fn(x, y)
            return y

        def call_cand():
            y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            c_fn(x, y)
            return y

        def call_torch():
            return torch.sum(x, dim=-1, keepdim=True)

        ref_fn = call_parent if mode in ("aa", "vs_parent") else call_torch
        ref_label = "parent" if mode in ("aa", "vs_parent") else "pytorch"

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
                    "m": m,
                    "n": n,
                    "group": g,
                    "role": role,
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
        w = csv.DictWriter(f, fieldnames=["mode", "shape_id", "m", "n", "group", "role", "label", "mean_us"])
        w.writeheader()
        w.writerows(rows_csv)
    return {"mode": mode, "seed": seed, "csv": str(csv_path), "shapes": shapes_summary}


def _sweep_worker(parent_path: Path, spec_path: Path) -> dict[str, Any]:
    import torch

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shape_id = str(spec["shape_id"])
    m, n = int(spec["m"]), int(spec["n"])
    entries = list(spec.get("entries") or [])

    parent_mod = _load_module_from_path(parent_path, "sweep_parent_reduce")
    p_fn = parent_mod.build(m, n)

    torch.manual_seed(2026)
    x = torch.randn((m, n), device="cuda", dtype=torch.float32)
    ref = torch.sum(x, dim=-1, keepdim=True)

    def call_parent():
        y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        p_fn(x, y)
        return y

    warmup, groups, iters = 5, 7, 40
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
            c_mod = _load_module_from_path(src_p, f"sweep_reduce_cand_{idx}")
            c_fn = c_mod.build(m, n)
            hip_src = c_fn.get_kernel_source() if hasattr(c_fn, "get_kernel_source") else str(getattr(c_mod, "HIP_SOURCE", ""))
            audit = audit_compiled_hip(hip_src, claimed_mechanism="hybrid_structural")

            y_chk = torch.empty((m, 1), device="cuda", dtype=torch.float32)
            c_fn(x, y_chk)
            torch.cuda.synchronize()
            max_err = float((y_chk - ref).abs().max().item())
            if not math.isfinite(max_err) or max_err > 1e-2:
                item.update({"status": "correctness_failed", "max_abs_err": max_err})
                results.append(item)
                continue

            def call_cand():
                y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
                c_fn(x, y)
                return y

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
                "max_abs_err": round(max_err, 7),
                "allreduce_count": int(audit.get("allreduce_count", 0)),
                "wave_shfl_count": int(audit.get("wave_shfl_count", 0)),
                "global_vec_loads": int(audit.get("global_vec_load_count", 0)),
                "syncthreads_count": int(audit.get("syncthreads_count", 0)),
                "parent_median_us": round(p_med, 3),
                "cand_median_us": round(c_med, 3),
                "speedup_vs_parent": round(p_med / c_med, 4),
            })
        except Exception as exc:
            item.update({"status": "failed", "error": str(exc)[:300]})
        results.append(item)

    results.sort(key=lambda r: (r.get("status") == "ok", float(r.get("speedup_vs_parent") or 0.0)), reverse=True)
    return {"shape_id": shape_id, "m": m, "n": n, "results": results}


def _profile_r07_worker(cand_path: Path, m: int = 4, n: int = 16384) -> int:
    import torch

    mod = _load_module_from_path(cand_path, "prof_cand")
    torch.manual_seed(2026)
    x = torch.randn((m, n), device="cuda", dtype=torch.float32)
    fn = mod.build(m, n)
    for _ in range(5):
        y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        fn(x, y)
    torch.cuda.synchronize()
    iters = 15 if (m * n) >= 4_000_000 else 20
    for _ in range(iters):
        y = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        fn(x, y)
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
        if "distribution" in first or "Philox" in first:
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
    shape_id: str = "R07",
    m: int = 4,
    n: int = 16384,
    parent_ref: dict[str, Any] | None = None,
    parent_isa: dict[str, Any] | None = None,
    pure_tilelang: bool = False,
) -> dict[str, Any]:
    prof_dir = out_dir / "profiles" / cid
    prof_dir.mkdir(parents=True, exist_ok=True)
    worker_cmd = [
        sys.executable, str(script_path),
        "--worker-profile", str(cand_path),
        "--profile-m", str(m),
        "--profile-n", str(n),
    ]
    env = dict(os.environ)
    env["TMPDIR"] = str(prof_dir)
    env["TMP"] = str(prof_dir)
    env["TEMP"] = str(prof_dir)

    # 1) hip-trace --stats
    cmd_stats = [
        "/opt/dtk/bin/hipprof", "--hip-trace", "--stats",
        "-d", str(prof_dir / "stats"),
        "-o", str(prof_dir / "stats" / "trace"),
        *worker_cmd,
    ]
    r_stats = subprocess.run(cmd_stats, capture_output=True, text=True, timeout=180, check=False, env=env)
    (prof_dir / "hipprof_stats.log").write_text(
        f"RC={r_stats.returncode}\nSTDOUT:\n{r_stats.stdout}\nSTDERR:\n{r_stats.stderr}\n", encoding="utf-8"
    )
    kernel_us = None
    total_launches = 0
    kernel_breakdown: list[dict[str, Any]] = []
    for csv_p in sorted((prof_dir / "stats").rglob("*.csv")):
        try:
            with csv_p.open("r", encoding="utf-8", errors="ignore") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if not rows:
            continue
        cols = set(rows[0].keys())
        if "Name" in cols and ("AverageNs" in cols or "AvgNs" in cols):
            avg_k = "AverageNs" if "AverageNs" in cols else "AvgNs"
            calls_k = "Calls" if "Calls" in cols else None
            for row in rows:
                kname = row.get("Name", "")
                if "distribution" in kname or "Philox" in kname:
                    continue
                try:
                    avg_us = float(row[avg_k]) / 1000.0
                    calls = int(float(row[calls_k])) if calls_k and row.get(calls_k) else 0
                    kernel_breakdown.append({"kernel_name": kname, "avg_us": avg_us, "calls": calls})
                except Exception:
                    pass
            if kernel_breakdown:
                kernel_us = sum(k["avg_us"] for k in kernel_breakdown)
                total_launches = sum(k["calls"] for k in kernel_breakdown)
                break

    # 2) Triple-PMC (--pmc, --pmc-read, --pmc-write) compacted to 9 high-signal metrics (drops PID/handle/setup noise)
    triple = collect_triple_pmc(
        worker_cmd=worker_cmd,
        out_dir=prof_dir,
        logical_input_bytes=m * n * 4,
        logical_output_bytes=m * 1 * 4,
    )
    cand_k = (triple.get("kernels") or [{}])[0]
    if parent_ref is None:
        parent_ref = {
            "wall_us": 9.35, "kernel_us": 4.69, "grid_blocks": 4, "workgroup_size": 128,
            "vgpr": 24, "sgpr": 16, "lds_bytes": 512, "scratch_bytes": 0,
            "alu_pct": 0.048, "lds_bank_conflict_pct": 0.0, "l1_stall_pct": 0.05, "l2_hit_pct": 2.57,
        }
    diff_card = diff_parent_vs_candidate(
        operator_kind="reduce_sum",
        parent_metrics=parent_ref,
        cand_metrics=cand_k,
        parent_isa=parent_isa,
        cand_isa=cand_isa,
        pure_tilelang=pure_tilelang,
    ) if cand_k else None

    return {
        "candidate_id": cid,
        "shape_id": shape_id,
        "dims": {"m": m, "n": n},
        "sum_kernel_avg_us": kernel_us,
        "total_profiled_launches": total_launches,
        "kernel_breakdown": kernel_breakdown,
        "pmc_compact": triple.get("kernels"),
        "parent_vs_cand_diff": diff_card,
        "dynamic_unknown": triple.get("dynamic_unknown"),
        "raw_dir": str(prof_dir),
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

    # Optional shared admission check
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
    skill_md = skill_dir / "SKILL.md"
    reduce_md = skill_dir / "references" / "reduce-sum.md"
    files = {}
    hasher = hashlib.sha256()
    for p in (skill_md, reduce_md):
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
    max_turns: int = 20,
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
    target_sid, target_m, target_n = active_shapes[0]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from runner.device import verify_assigned_device

    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = verify_assigned_device()
    parent_path = repo_root / "kernels/hcu/reduce_sum_fp32.py"
    parent_source = parent_path.read_text(encoding="utf-8")
    script_path = Path(__file__).resolve()

    skill_bundle = _load_skill_bundle(skill_dir)
    _save_json(out / "skill_manifest.json", {
        "skill_dir": skill_bundle["skill_dir"],
        "files": skill_bundle["files"],
        "bundle_sha256": skill_bundle["bundle_sha256"],
    })

    hw_env = json.loads((hardware_dir / "environment.json").read_text(encoding="utf-8"))
    hw_snap = json.loads((hardware_dir / "hardware_snapshot.json").read_text(encoding="utf-8"))
    mon_base = json.loads((hardware_dir / "parent_baselines_monday.json").read_text(encoding="utf-8"))
    pmc_r07_path = hardware_dir / "raw_records" / "hipprof_reduce_R07_pmc_trace.txt"
    pmc_r07_summary = _parse_pmc_trace(pmc_r07_path)

    reduce_baselines = [r for r in mon_base["records"] if r["task_key"] == "op02_f32_weekly_v2"]
    registered_evidence_ids = {
        "monday_environment",
        "monday_hardware_snapshot",
        "monday_parent_baselines",
        "pmc_reduce_R07",
        "parent_source_reduce_sum_fp32",
    }
    if is_pure:
        registered_evidence_ids.add(f"parent_profile_{target_sid}" if ablation_arm != "wall_only" else f"parent_wall_{target_sid}")

    if self_check:
        gate = _run_correctness_gate(parent_path, target_shape=target_sid if is_pure else None)
        aa = _time_pair_worker(parent_path, parent_path, "aa", out / "self_check_aa.csv", 2026, shape_suite, target_sid if is_pure else None)
        res = {
            "mode": "self_check",
            "session_mode": session_mode,
            "target_shape": target_sid if is_pure else None,
            "pci_bus_id": dev["pci_bus_id"],
            "skill_bundle_sha256": skill_bundle["bundle_sha256"],
            "parent_correctness": {"passed": gate["passed"], "checks": gate["checks_passed"], "max_abs_err": gate["max_abs_err"]},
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
    shapes_desc = ", ".join(f"{sid}({m}x{n})" for sid, m, n in active_shapes)
    if is_pure:
        sys_prompt = _build_pure_source_system_prompt(target_sid, target_m, target_n, ablation_arm)
        user_prompt = (
            f"Begin pure-TileLang ReduceSum optimization on BW1000 ({dev['pci_bus_id']}) for target shape "
            f"{target_sid} ({target_m}x{target_n}), ablation_arm='{ablation_arm}'. "
            f"Budget: at most {max_candidates} valid pure-TileLang candidates (with up to {max_repairs_per_slot} syntax/correctness repair turns per slot). "
            "Start by calling inspect_hardware_and_parent."
        )
    else:
        sys_prompt = SYSTEM_PROMPT
        user_prompt = (
            f"Begin the Week 5 ReduceSum structural optimization session on BW1000 HCU4 (0000:86:00.0) using shape_suite='{shape_suite}'. "
            f"Active benchmark shapes ({len(active_shapes)} total — 2 small, 4 medium, 4 large, mixing square and tall/wide narrow): {shapes_desc}. "
            f"Budget: at most {max_candidates} valid structural candidates and 6 micro-sweeps. "
            "Start by calling inspect_hardware_and_parent."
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
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=480, check=False)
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
                "--target-shape", target_sid,
                "--out-json", str(p_gate_json),
            ]
            subprocess.run(g_cmd, capture_output=True, text=True, timeout=300, check=False)
            if p_gate_json.is_file():
                pg = json.loads(p_gate_json.read_text(encoding="utf-8"))
                p_hip = (pg.get("hip_sources") or {}).get(target_sid) or ""
                if p_hip:
                    (p_dir / "parent_compiled.hip").write_text(p_hip, encoding="utf-8")
                    parent_hip_audit = audit_compiled_hip(p_hip)
                    parent_isa = compile_and_analyze_hip_isa(
                        p_hip,
                        operator_kind="reduce_sum",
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
                shape_id=target_sid, m=target_m, n=target_n,
                pure_tilelang=True,
            )
            pmc_k = (p_prof.get("pmc_compact") or [None])[0]
            if pmc_k is not None:
                pmc_k = dict(pmc_k, wall_us=round(parent_wall_us, 3))

        health_card = build_per_shape_health_card(
            operator_kind="reduce_sum",
            shape_id=target_sid,
            dims={"m": target_m, "n": target_n},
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
        ok, errs, info = validate_week5_proposal(
            parent_source, cand_src, proposal_meta, registered_evidence_ids,
            pure_tilelang=is_pure,
        )
        if is_pure:
            errs = list(errs) + validate_pure_source_causal_chain(proposal_meta, ablation_arm=ablation_arm)
            ok = len(errs) == 0
        cid = f"C{len(candidates) + 1}"
        c_dir = out / "candidates" / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        cand_file = c_dir / "candidate.py"
        cand_file.write_text(cand_src, encoding="utf-8")
        diff_txt = "".join(difflib.unified_diff(
            parent_source.splitlines(True), cand_src.splitlines(True),
            fromfile="a/reduce_sum_fp32.py", tofile=f"b/{cid}.py"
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
        cmd = [sys.executable, str(script_path), "--worker-gate", str(cand_file), "--out-json", str(gate_json)]
        if is_pure:
            cmd.extend(["--target-shape", target_sid])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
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
        rep_hip = (
            (gate.get("hip_sources") or {}).get(target_sid)
            or (gate.get("hip_sources") or {}).get("R07")
            or next(iter((gate.get("hip_sources") or {}).values()), "")
        )
        isa_summary = compile_and_analyze_hip_isa(
            rep_hip,
            operator_kind="reduce_sum",
            include_dirs=[str(repo_root / "third_party" / "tilelang-hygon" / "src")],
            save_asm_path=c_dir / "compiled.s",
        )
        fp = compute_compiled_fingerprint(hip_blob, {"shapes": [s[0] for s in active_shapes]}, cand_src)
        dup_of = seen_device_keys.get(fp["combined_device_key"])
        if dup_of and hip_blob and not hip_blob.startswith("### R05\nwrapper:"):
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
                        "target_shape": {"shape_id": target_sid, "m": target_m, "n": target_n},
                        "registered_evidence_ids": sorted(registered_evidence_ids),
                        "budgets": {
                            "max_valid_candidates": max_candidates,
                            "used_valid_candidates": len([c for c in candidates.values() if c.get("valid")]),
                            "max_repairs_per_slot": max_repairs_per_slot,
                        },
                        "target_shape_health_card": p_live["health_card"],
                        "parent_source": parent_source,
                        "tilelang_cheatsheet": TILELANG_HYGON_CHEATSHEET,
                    }
                    if ablation_arm != "wall_only":
                        payload["hardware"] = hw_env["device"]
                        payload["gfx936_microarch_card"] = get_compact_microarch_card()
                    if ablation_arm == "hw_profile_skill":
                        payload["skill_bundle_sha256"] = skill_bundle["bundle_sha256"]
                        payload["skill_guidance"] = skill_bundle["combined_text"]
                    return payload

                parent_diag = analyze_kernel_bottleneck(
                    operator_kind="reduce_sum",
                    wall_us=9.35,
                    kernel_us=4.69,
                    grid_blocks=4,
                    workgroup_size=128,
                    vgpr_count=24,
                    lds_bytes=512,
                    scratch_bytes=0,
                    global_vec_loads=0,
                    allreduce_count=1,
                )
                return {
                    "pci_bus_id": dev["pci_bus_id"],
                    "shape_suite": shape_suite,
                    "active_shapes": [{"shape_id": sid, "m": m, "n": n} for sid, m, n in active_shapes],
                    "registered_evidence_ids": sorted(registered_evidence_ids),
                    "budgets": {
                        "max_valid_candidates": max_candidates,
                        "used_valid_candidates": len([c for c in candidates.values() if c.get("valid")]),
                        "max_micro_sweeps": 6,
                        "used_micro_sweeps": sweep_count,
                    },
                    "hardware": hw_env["device"],
                    "gfx936_microarch_card": get_compact_microarch_card(),
                    "monday_reduce_baselines": reduce_baselines,
                    "pmc_reduce_R07": pmc_r07_summary,
                    "parent_bottleneck_diagnosis": parent_diag,
                    "parent_source": parent_source,
                    "skill_bundle_sha256": skill_bundle["bundle_sha256"],
                    "tilelang_cheatsheet": TILELANG_HYGON_CHEATSHEET,
                    "skill_guidance": skill_bundle["combined_text"],
                }

            if name == "estimate_reduce_config":
                cfgs = args.get("configs") or []
                if not isinstance(cfgs, list) or not cfgs:
                    return {"status": "error", "error": "configs must be a non-empty list"}
                rows = []
                for idx, cfg in enumerate(cfgs[:12]):
                    label = str(cfg.get("label") or f"cfg_{idx+1}")
                    per_shape = {}
                    for sid, m, n in active_shapes:
                        per_shape[sid] = estimate_reduce_resources(
                            m=m, n=n,
                            strategy=str(cfg["strategy"]),
                            threads=int(cfg["threads"]),
                            unroll=int(cfg["unroll"]),
                            split_k=int(cfg.get("split_k", 1)),
                        )
                    rows.append({"label": label, "cfg": cfg, "estimates": per_shape})
                return {"status": "ok", "estimates": rows}

            if name == "micro_sweep_reduce":
                if sweep_count >= 6:
                    return {"status": "rejected_budget", "error": "Already reached max_micro_sweeps=6"}
                shape_id = str(args.get("shape_id") or "")
                shape_map = {sid: (m, n) for sid, m, n in active_shapes}
                if shape_id not in shape_map:
                    return {"status": "error", "error": f"shape_id must be one of {sorted(shape_map)}"}
                m, n = shape_map[shape_id]
                cfgs = list(args.get("configs") or [])[:8]
                if not cfgs:
                    return {"status": "error", "error": "configs must be a non-empty list (<=8)"}

                sweep_count += 1
                s_dir = out / "sweeps" / f"S{sweep_count}_{shape_id}"
                s_dir.mkdir(parents=True, exist_ok=True)
                entries = []
                filtered_out = []
                for idx, cfg in enumerate(cfgs):
                    sk = int(cfg.get("split_k", 1))
                    label = str(cfg.get("label") or f"{cfg['strategy']}_t{cfg['threads']}_u{cfg['unroll']}_sk{sk}")
                    est = estimate_reduce_resources(
                        m=m, n=n,
                        strategy=str(cfg["strategy"]),
                        threads=int(cfg["threads"]),
                        unroll=int(cfg["unroll"]),
                        split_k=sk,
                    )
                    if not est["feasible"]:
                        filtered_out.append({"label": label, "cfg": cfg, "status": "filtered_infeasible", "warnings": est["warnings"]})
                        continue
                    if str(cfg["strategy"]) == "hip_direct_vec4":
                        hcfg = {"threads": int(cfg["threads"]), "unroll_vec4": min(4, int(cfg.get("unroll", 1))), "use_vec4": True}
                        src = compose_hip_reduce_module_source(
                            low_m_short_cfg=hcfg, low_m_long_cfg=hcfg,
                            high_m_short_cfg=hcfg, high_m_long_cfg=hcfg,
                        )
                    else:
                        src = compose_reduce_source(low_m_cfg=cfg, high_m_cfg=cfg)
                    src_p = s_dir / f"cfg_{idx+1}.py"
                    src_p.write_text(src, encoding="utf-8")
                    entries.append({"label": label, "cfg": cfg, "source_path": str(src_p), "resource_estimate": est})

                if not entries:
                    return {"status": "all_filtered_infeasible", "shape_id": shape_id, "filtered_out": filtered_out}

                spec_p = s_dir / "sweep_spec.json"
                out_p = s_dir / "sweep_results.json"
                _save_json(spec_p, {"shape_id": shape_id, "m": m, "n": n, "entries": entries})
                cmd = [
                    sys.executable, str(script_path),
                    "--worker-sweep",
                    "--parent-path", str(parent_path),
                    "--sweep-spec", str(spec_p),
                    "--out-json", str(out_p),
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=480, check=False)
                if p.returncode != 0 or not out_p.is_file():
                    return {"status": "sweep_worker_failed", "error_tail": (p.stderr or p.stdout or "")[-1500:]}
                res = json.loads(out_p.read_text(encoding="utf-8"))
                res["filtered_out"] = filtered_out
                res["sweep_id"] = f"S{sweep_count}_{shape_id}"
                sweep_records.append(res)
                return res

            if name == "compose_and_verify_reduce":
                low_cfg = args.get("low_m_cfg")
                high_cfg = args.get("high_m_cfg")
                short_col_cfg = args.get("short_col_cfg")
                high_m_long_cfg = args.get("high_m_long_cfg")
                cu_thr = int(args.get("cu_threshold_rows") or 80)
                try:
                    if str((low_cfg or {}).get("strategy")) == "hip_direct_vec4" or str((high_cfg or {}).get("strategy")) == "hip_direct_vec4":
                        l_hcfg = {"threads": int(low_cfg["threads"]), "unroll_vec4": min(4, int(low_cfg.get("unroll", 1))), "use_vec4": True}
                        h_hcfg = {"threads": int(high_cfg["threads"]), "unroll_vec4": min(4, int(high_cfg.get("unroll", 1))), "use_vec4": True}
                        hl_hcfg = (
                            {"threads": int(high_m_long_cfg["threads"]), "unroll_vec4": min(4, int(high_m_long_cfg.get("unroll", 1))), "use_vec4": True}
                            if high_m_long_cfg else h_hcfg
                        )
                        sc_hcfg = (
                            {"threads": int(short_col_cfg["threads"]), "unroll_vec4": min(4, int(short_col_cfg.get("unroll", 1))), "use_vec4": True}
                            if short_col_cfg else {"threads": 64, "unroll_vec4": 1, "use_vec4": True}
                        )
                        cand_src = compose_hip_reduce_module_source(
                            low_m_short_cfg=l_hcfg,
                            low_m_long_cfg=l_hcfg,
                            high_m_short_cfg=h_hcfg,
                            high_m_long_cfg=hl_hcfg,
                            short_col_cfg=sc_hcfg,
                            cu_threshold_rows=cu_thr,
                        )
                    else:
                        cand_src = compose_reduce_source(low_m_cfg=low_cfg, high_m_cfg=high_cfg, cu_threshold_rows=cu_thr)
                except Exception as exc:
                    return {"status": "compose_rejected", "error": str(exc)}
                proposal_meta = {
                    "parent_evidence_ids": args.get("parent_evidence_ids"),
                    "bottleneck_hypothesis": args.get("bottleneck_hypothesis"),
                    "expected_metric_change": args.get("expected_metric_change"),
                    "falsification": args.get("falsification"),
                    "mechanism_family": args.get("mechanism_family", "hybrid_structural"),
                    "composed_dispatch": {"low_m_cfg": low_cfg, "high_m_cfg": high_cfg, "cu_threshold_rows": cu_thr},
                }
                return _register_and_verify_candidate(cand_src, proposal_meta)

            if name == "submit_structural_candidate":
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
                    return {"status": "error", "error": f"candidate {cid!r} not found or did not pass correctness"}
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
                for idx, (wname, seed) in enumerate((("screen", 3001), ("confirm-1", 3002), ("confirm-2", 3003)), start=1):
                    wp = _run_subprocess_timing(cand_p, "vs_parent", t_dir / f"{idx:02d}_{wname}_vs_parent.csv", seed)
                    wt = _run_subprocess_timing(cand_p, "vs_pytorch", t_dir / f"{idx:02d}_{wname}_vs_pytorch.csv", seed)
                    for sid, sdata in wp["shapes"].items():
                        sdata["window_class"] = _classify_window(sdata["speedup"], gate_g, max(sdata["ref_rel_iqr"], sdata["cand_rel_iqr"]))
                    windows_parent.append({"window": wname, **wp})
                    windows_torch.append({"window": wname, **wt})

                per_shape_verdict = {}
                for sid, _, _ in active_shapes:
                    p_classes = [w["shapes"][sid]["window_class"] for w in windows_parent]
                    p_spds = [w["shapes"][sid]["speedup"] for w in windows_parent]
                    t_spds = [w["shapes"][sid]["speedup"] for w in windows_torch]
                    p_meds = [w["shapes"][sid]["cand_median_us"] for w in windows_parent]
                    p_p90s = [w["shapes"][sid]["cand_p90_us"] for w in windows_parent]
                    ref_meds = [w["shapes"][sid]["ref_median_us"] for w in windows_parent]
                    consistent = p_classes[0] if len(set(p_classes)) == 1 else "mixed"
                    per_shape_verdict[sid] = {
                        "window_classes": p_classes,
                        "three_window_verdict": consistent,
                        "parent_over_cand_range": [round(min(p_spds), 4), round(max(p_spds), 4)],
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
                        shape_id=target_sid, m=target_m, n=target_n,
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
                            f"You have only tested {len(valid_cands)}/{max_candidates} valid candidates (tried={tried}). "
                            "Do not stop based on paper estimates alone; submit a second valid candidate testing a distinct structural mechanism before retaining parent."
                        ),
                    }
                if action == "archive_candidate":
                    cand = candidates.get(sel or "")
                    if not cand or not cand.get("paired_benchmark") or not cand["paired_benchmark"].get("promotion_eligible"):
                        return {
                            "status": "rejected",
                            "error": "archive_candidate requires a candidate with promotion_eligible=True (3-window gain on >=1 shape and zero regressions). Use retain_parent instead.",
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
        "schema_version": "week5-reducesum-agent-v3-pure-source" if is_pure else "week5-reducesum-agent-v2",
        "session_mode": session_mode,
        "target_shape": target_sid if is_pure else None,
        "ablation_arm": ablation_arm if is_pure else None,
        "shape_suite": shape_suite,
        "active_shapes": [{"shape_id": sid, "m": m, "n": n} for sid, m, n in active_shapes],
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
    # Worker modes
    parser.add_argument("--worker-gate", type=Path, default=None)
    parser.add_argument("--worker-time", action="store_true")
    parser.add_argument("--worker-sweep", action="store_true")
    parser.add_argument("--sweep-spec", type=Path, default=None)
    parser.add_argument("--worker-profile", type=Path, default=None)
    parser.add_argument("--profile-m", type=int, default=4)
    parser.add_argument("--profile-n", type=int, default=16384)
    parser.add_argument("--parent-path", type=Path, default=None)
    parser.add_argument("--cand-path", type=Path, default=None)
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    if args.worker_gate is not None:
        try:
            res = _run_correctness_gate(args.worker_gate, target_shape=args.target_shape)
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
        return _profile_r07_worker(args.worker_profile, m=args.profile_m, n=args.profile_n)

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
