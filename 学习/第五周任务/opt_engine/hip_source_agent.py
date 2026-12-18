"""Autonomous Free-Form HIP C++ Source-Synthesis & Evolutionary Agent (v2) for BW1000.

Replaces template-only parameter tuning with genuine code-level algorithm synthesis:
1. Roofline + library headroom router (`ALGO_REWRITE_REQUIRED` when gap >= 1.5x).
2. On-demand compact `gfx936` algorithmic pattern cards (`retrieve_algo_patterns`).
3. Cheap free-form HIP C++ synthesis + self-repair sandbox (up to 8 iterations,
   decoupled from formal 3-window benchmark budget).
4. Multi-generation `EvolutionArchive` tracking elite `.hip` nodes & falsified routes.
5. Formal 3-independent-window paired + anti-noise A/A + triple-PMC verification.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

OPT_DIR = Path(__file__).resolve().parent
WEEK5_ROOT = OPT_DIR.parent
if str(WEEK5_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEK5_ROOT))

from opt_engine.aa_guard import AAUnsafeError, run_aa_with_stability_gate
from opt_engine.algo_patterns import retrieve_algo_patterns
from opt_engine.bottleneck_analyzer import diff_parent_vs_candidate
from opt_engine.evolution_archive import EvolutionArchive
from opt_engine.gfx936_microarch import get_compact_microarch_card
from opt_engine.hip_sandbox import (
    apply_hip_patch,
    compile_and_sandbox_test_mmac,
    validate_freeform_hip_source,
)
from opt_engine.isa_analyzer import compile_and_analyze_hip_isa
from opt_engine.pmc_collector import collect_triple_pmc
from opt_engine.roofline_router import analyze_roofline_headroom

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_target_and_archive",
            "description": (
                "Read the target shape, BW1000 gfx936 microarchitecture card (80 CU, wave64, NO AGPR, 64 KiB LDS), "
                "Roofline+library headroom route, baseline triple-PMC, current champion .hip source code, "
                "its real gfx936 ISA summary, and the evolutionary archive digest."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Optional verified node_id (e.g. 'N0' or 'N2') whose .hip source to inspect; defaults to current champion.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_algo_patterns",
            "description": (
                "Retrieve 1-2 compact (<1 KB) AMD gfx936 algorithmic pattern cards on demand "
                "(e.g., hip_primitives_header, split_k_gemm, stream_k_persistent, lds_xor_swizzle_write_read, "
                "gfx9_mmac_pingpong_sched, warp_shuffle_epilogue)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "operator_kind": {"type": "string", "enum": ["matmul", "reduce_sum", "softmax"]},
                },
                "required": ["tags"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "synthesize_and_test_hip_kernel",
            "description": (
                "Submit genuine free-form HIP C++ kernel source (PREFER surgical `edits` against `parent_node_id` for repairs/local changes to cut generation latency 3-5x; use full `hip_source` ONLY for a brand-new multi-kernel rewrite). "
                "Runs anti-cheat + DTK 25.04 HIP API preflight, hipcc -O3 --offload-arch=gfx936 compilation, "
                "2-seed numerical correctness (with exact line/coordinate repair diagnostics on failure), "
                "real gfx936 ISA analysis, and fast interleaved timing vs base and torch.mm. "
                "Cheap sandbox budget (up to max_sandbox_iters), separate from formal 3-window verification."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_node_id": {"type": "string"},
                    "algorithm_family": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "hip_source": {
                        "type": "string",
                        "description": "Complete standalone HIP C++ extension source defining `void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C)`. Provide either `hip_source` OR `edits`.",
                    },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                            "additionalProperties": False,
                        },
                        "description": "Exact target->replacement edits against parent_node_id's .hip source.",
                    },
                },
                "required": ["parent_node_id", "algorithm_family", "hypothesis"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "profile_hip_node",
            "description": (
                "Run full hipprof triple-PMC (--pmc, --pmc-read, --pmc-write) on a verified archive node_id "
                "and return compact PMC metrics (lds_bank_conflict_pct, l1_stall_pct, l2_read_amplification, vgpr, sgpr, alu_pct) "
                "plus parent-vs-candidate diagnostic diff."
            ),
            "parameters": {
                "type": "object",
                "properties": {"node_id": {"type": "string"}},
                "required": ["node_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "formal_verify_and_finalize",
            "description": (
                "Run official anti-noise A/A calibration + 3 independent subprocess paired windows (vs base & vs torch.mm) "
                "+ multi-seed & lifecycle correctness gate on the best verified `selected_node_id`, then finalize the session."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selected_node_id": {"type": "string"},
                    "stop_reason": {"type": "string"},
                },
                "required": ["selected_node_id", "stop_reason"],
                "additionalProperties": False,
            },
        },
    },
]

SYSTEM_PROMPT = """You are an autonomous BW1000 (gfx936, 80 CU, wave64, 64 KiB LDS/block, NO independent AGPR) GPU algorithm & kernel synthesis engineer.
Unlike a parameter tuner, your job is to ACTUALLY REWRITE AND EVOLVE NATIVE HIP C++ KERNEL SOURCE CODE to close large Roofline/library gaps.

Core Rules & Workflow:
1. Start by calling `inspect_target_and_archive` to examine the Roofline headroom route, baseline triple-PMC, real gfx936 ISA, and the exact `.hip` source code of `N0`.
2. Call `retrieve_algo_patterns` using the recommended tags from `roofline_route` (ALWAYS include `hip_primitives_header` when editing strong baselines so you can reuse `#include "hip_primitives.cuh"` verified 0%-BC swizzles and 3-shuffle epilogues instead of re-deriving bit math by hand!).
3. Author genuine algorithmic/microarchitectural HIP C++ changes via `synthesize_and_test_hip_kernel`.
   - STRICT SINGLE-MECHANISM GEN-1 RULE (CRITICAL — DO NOT VIOLATE): NEVER change tile size + thread count + LDS layout + epilogue all at once in Generation 1!
     * When `NARROW_16B_LDS_WRITES` is present on a strong baseline (e.g., 2048^3 N0), Generation 1 MUST be a tiny surgical `edits` patch that ONLY adds `#include "hip_primitives.cuh"` and replaces `C_epi` with `hlk_gfx936::warp_shuffle_store_c_fp16<RM, RN>(...)` — locking in a verified +8% champion `N1` on the VERY FIRST try!
     * ONLY AFTER you hold a verified faster champion `N1`, evolve `N2` from `N1` with the next single structural leap (e.g., 256T 2-blk/CU `128x128x32` using flat `hlk_gfx936::a_lds_idx_bk32(r, k4)` on `half4_t A_lds[BM*8]` + `hlk_gfx936::b_swizzle_0bc(col)` + `REG_PF`).
   - COMPOSABLE PRIMITIVES RULE: Include `#include "hip_primitives.cuh"` and ALWAYS call primitives with explicit `hlk_gfx936::` prefix (NEVER write `using namespace hlk_gfx936;` so you never collide with N0's `swizzle_cta` or `half4_t`!). Use `hlk_gfx936::a_lds_idx_bk32(r, k4)` on a flat 1D `half4_t A_lds[BM * 8]` array so write and read indexing are guaranteed identical!
   - PATCH-FIRST SPEED RULE: Whenever modifying an existing kernel or fixing a compile/correctness error, ALWAYS use surgical `edits` against `parent_node_id` instead of re-emitting 200 lines of full `hip_source`. Only send full `hip_source` when introducing a completely new kernel framework (e.g., 2-kernel Split-K or 256T tile change). Keep reasoning concise.
   - Entry point MUST stay `void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C)` and MUST use `__builtin_amdgcn_mmac_f32_16x16x16f16` (no rocBLAS/hipBLAS/torch::mm).
   - If compilation or correctness fails, read the exact line/coordinate `microscope` diagnostic (which pinpoints transpose, `row0_col_map_0_to_15`, or dropped tail-K16!) and repair your code on the next sandbox turn — do NOT give up after 1 error!
   - Remember gfx936 & DTK 25.04 HIP facts: wave64 (`lane_r = lane & 15`, `lane_g = lane >> 4`, `THREADS == WM * WN * 64`), NO AGPR (`v_mmac` accumulates in VGPR; >128 VGPR drops residency to 4w/CU; check `isa_summary.occupancy.blocks_per_cu` — 512T at 124 VGPR is ONLY 1 blk/CU whereas 256T at <=128 VGPR is 2 blk/CU!; NEVER lambda-capture `uint4 pf[4]` or it spills 24 B scratch!), `half4_t` = `_Float16 __attribute__((ext_vector_type(4)))`, DTK 25.04 HIP has NO `__ldcg()` and `__shfl_xor` ONLY accepts scalar `float`/`int`, and AMD gfx9 vL1D is NOT cross-CU coherent across `__threadfence()` (use 2-kernel Stage 1 + Stage 2 for Split-K!).
4. When a synthesized node beats the champion cleanly, call `profile_hip_node` to inspect its real triple-PMC (`lds_bank_conflict_pct`, `l1_stall_pct`, `l2_read_amplification`, `alu_pct`) and use the diff card to evolve Generation 2 / Generation 3 on top of your new champion!
5. Before running out of turns/budget, call `formal_verify_and_finalize(selected_node_id=champion_id, stop_reason=...)` to lock in official 3-independent-window paired evidence."""


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_hip_fn(hip_path: Path, cache_dir: Path):
    import torch
    from torch.utils.cpp_extension import load_inline

    src = hip_path.read_text(encoding="utf-8")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    h = hashlib.sha256(f"{arch}:{src}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_synth_mmac_{h}"
    bdir = cache_dir / ext_name
    bdir.mkdir(parents=True, exist_ok=True)
    extra_includes = [
        str(p)
        for p in (Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"), OPT_DIR)
        if p.is_dir()
    ]
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=src,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        extra_include_paths=extra_includes,
        build_directory=str(bdir),
        verbose=False,
    )
    return mod.hip_mmac_gemm_fp16


def _worker_sandbox(base_hip: Path, cand_hip: Path, dims: tuple[int, int, int], cache_dir: Path, save_dir: Path) -> dict[str, Any]:
    parent_fn = _load_hip_fn(base_hip, cache_dir)
    cand_src = cand_hip.read_text(encoding="utf-8")
    return compile_and_sandbox_test_mmac(
        cand_src,
        target_dims=dims,
        parent_fn=parent_fn,
        cache_dir=cache_dir,
        save_dir=save_dir,
    )


def _worker_formal_time(
    base_hip: Path,
    cand_hip: Path,
    dims: tuple[int, int, int],
    mode: str,
    seed: int,
    cache_dir: Path,
) -> dict[str, Any]:
    import torch

    m, k, n = dims
    torch.manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1

    base_fn = _load_hip_fn(base_hip, cache_dir)
    if mode == "aa":
        ref_fn = lambda: _call_hip(base_fn, a, b, m, n)
        tgt_fn = lambda: _call_hip(base_fn, a, b, m, n)
        ref_label = "base_hip"
    elif mode == "vs_parent":
        cand_fn = _load_hip_fn(cand_hip, cache_dir)
        ref_fn = lambda: _call_hip(base_fn, a, b, m, n)
        tgt_fn = lambda: _call_hip(cand_fn, a, b, m, n)
        ref_label = "base_hip"
    elif mode == "vs_pytorch":
        cand_fn = _load_hip_fn(cand_hip, cache_dir)
        ref_fn = lambda: torch.mm(a, b)
        tgt_fn = lambda: _call_hip(cand_fn, a, b, m, n)
        ref_label = "torch.mm"
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    # Multi-seed + lifecycle correctness on vs_parent screen
    if mode == "vs_parent" and seed == 4001:
        for cseed in (2026, 2027, 2028):
            torch.manual_seed(cseed)
            xa = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
            xb = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1
            xa0, xb0 = xa.clone(), xb.clone()
            xc = torch.empty((m, n), device="cuda", dtype=torch.float16)
            cand_fn(xa, xb, xc)
            torch.cuda.synchronize()
            assert torch.equal(xa, xa0) and torch.equal(xb, xb0), "input mutated"
            ref = (xa0.float() @ xb0.float()).half()
            err = (xc.float() - ref.float()).abs()
            tol = 5e-3 + 5e-3 * ref.float().abs()
            assert torch.isfinite(xc).all() and not bool((err > tol).any().item()), f"formal check failed seed={cseed}"
        # Lifecycle check
        c1 = torch.empty((m, n), device="cuda", dtype=torch.float16)
        cand_fn(a, b, c1)
        c1_snap = c1.clone()
        a_alt = a * 2.0
        c2 = torch.empty((m, n), device="cuda", dtype=torch.float16)
        cand_fn(a_alt, b, c2)
        torch.cuda.synchronize()
        assert torch.equal(c1, c1_snap), "lifecycle aliasing detected"

    for _ in range(10):
        ref_fn()
        tgt_fn()
    torch.cuda.synchronize()

    groups, reps = 7, 30
    ref_s, tgt_s = [], []
    for g in range(groups):
        pair = [("r", ref_fn, ref_s), ("t", tgt_fn, tgt_s)] if g % 2 == 0 else [("t", tgt_fn, tgt_s), ("r", ref_fn, ref_s)]
        for _, fn, bkt in pair:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            bkt.append((t1 - t0) / 1000.0 / reps)

    def _stats(vals: list[float]) -> tuple[float, float, float]:
        s = sorted(vals)
        med = float(statistics.median(s))
        p90 = float(s[max(0, math.ceil(0.9 * len(s)) - 1)])
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        rel_iqr = (q3 - q1) / max(med, 1e-6)
        return med, p90, rel_iqr

    r_med, r_p90, r_iqr = _stats(ref_s)
    t_med, t_p90, t_iqr = _stats(tgt_s)
    return {
        "mode": mode,
        "seed": seed,
        "shapes": {
            "TARGET": {
                "ref_label": ref_label,
                "ref_median_us": r_med,
                "ref_p90_us": r_p90,
                "ref_rel_iqr": r_iqr,
                "cand_median_us": t_med,
                "cand_p90_us": t_p90,
                "cand_rel_iqr": t_iqr,
                "speedup": r_med / max(t_med, 1e-6),
            }
        },
    }


def _call_hip(fn, a, b, m: int, n: int):
    import torch

    c = torch.empty((m, n), device="cuda", dtype=torch.float16)
    fn(a, b, c)
    return c


def _worker_profile(hip_path: Path, dims: tuple[int, int, int], cache_dir: Path) -> int:
    import torch

    m, k, n = dims
    fn = _load_hip_fn(hip_path, cache_dir)
    torch.manual_seed(2026)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1
    for _ in range(3):
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        fn(a, b, c)
    torch.cuda.synchronize()
    for _ in range(15):
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        fn(a, b, c)
    torch.cuda.synchronize()
    return 0


def _load_model_cfg(repo_root: Path) -> dict[str, Any]:
    for cand in (repo_root / "configs" / "model.json", repo_root / "agent" / "model_config.json"):
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {
        "name": os.environ.get("HLK_MODEL_NAME", "Qwen3.8-Flash-Next"),
        "base_url": os.environ.get("HLK_MODEL_BASE_URL", "http://62.234.219.72:8003/v1"),
        "max_tokens": 12288,
        "temperature": 0.35,
        "enable_thinking": True,
        "thinking_token_budget": 2560,
        "timeout_seconds": 600,
    }


def _compute_step_token_budget(model_cfg: dict[str, Any], step: int) -> tuple[int, int]:
    """Adaptive (max_tokens, thinking_token_budget) to cut shared-LLM latency 2-3x while preserving retry safety."""
    cfg_max = int(model_cfg.get("max_tokens", 8192))
    cfg_think = int(model_cfg.get("thinking_token_budget", 1024))
    if step <= 3:
        # Initial inspection + Gen-1 architectural synthesis
        return min(cfg_max, 8192), min(cfg_think, 1024)
    # Repair / surgical edits / finalize turns
    return min(cfg_max, 4096), min(cfg_think, 512)


def _call_model(*, model_cfg: dict[str, Any], messages: list[dict[str, Any]], ledger: dict[str, Any], step: int) -> dict[str, Any]:
    base_url = model_cfg["base_url"].rstrip("/")
    url = base_url + "/chat/completions"
    cur_max_tokens, base_thinking = _compute_step_token_budget(model_cfg, step)
    enable_thinking = bool(model_cfg.get("enable_thinking", True))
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
            "temperature": float(model_cfg.get("temperature", 0.35)),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
        }
        if enable_thinking:
            t_budget = min(base_thinking, max(256, cur_max_tokens - 1536))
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
        ledger["model_calls"].append(
            {
                "step": step,
                "attempt": attempt,
                "max_tokens": cur_max_tokens,
                "finish_reason": finish,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "elapsed_sec": round(elapsed, 3),
                "response_id": raw.get("id"),
            }
        )
        if finish == "length" and cur_max_tokens < 32768 and attempt < 4:
            ledger["anomalies"].append({"step": step, "attempt": attempt, "type": "length_truncation", "old_max": cur_max_tokens})
            cur_max_tokens = min(32768, cur_max_tokens * 2)
            continue
        return choice.get("message") or {}
    raise RuntimeError("Exhausted model retries")


def _classify_window(speedup: float, min_gain: float, rel_iqr: float, max_iqr: float = 0.10) -> str:
    if rel_iqr > max_iqr:
        return "unstable"
    if speedup >= 1.0 + min_gain:
        return "gain"
    if speedup <= 1.0 / (1.0 + min_gain):
        return "regression"
    return "tie"


def run_evolution_session(
    *,
    out_dir: Path,
    base_hip_path: Path,
    shape_id: str,
    dims: tuple[int, int, int],
    repo_root: Path,
    cache_dir: Path,
    max_sandbox_iters: int = 4,
    max_turns: int = 12,
) -> dict[str, Any]:
    """Run an end-to-end free-form HIP source-synthesis evolutionary optimization campaign."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    m, k, n = dims
    dims_str = f"{m},{k},{n}"

    # Seed N0 in archive: run sandbox self-baseline + triple-PMC on base_hip_path
    n0_dir = out / "nodes" / "N0"
    n0_dir.mkdir(parents=True, exist_ok=True)
    n0_hip = n0_dir / "kernel.hip"
    n0_hip.write_text(base_hip_path.read_text(encoding="utf-8"), encoding="utf-8")

    def _run_sandbox_sub(cand_p: Path, save_d: Path) -> dict[str, Any]:
        out_j = save_d / "sandbox_result.json"
        cmd = [
            sys.executable, str(script_path),
            "--worker-sandbox",
            "--base-hip", str(n0_hip),
            "--cand-hip", str(cand_p),
            "--dims", dims_str,
            "--cache-dir", str(cache_dir),
            "--save-dir", str(save_d),
            "--out-json", str(out_j),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False)
        if p.returncode != 0 or not out_j.is_file():
            return {"status": "sandbox_crash", "error": (p.stderr or p.stdout or "")[-800:]}
        return json.loads(out_j.read_text(encoding="utf-8"))

    def _run_pmc_for_node(hip_p: Path, pdir: Path) -> dict[str, Any]:
        return collect_triple_pmc(
            worker_cmd=[
                sys.executable, str(script_path),
                "--worker-profile",
                "--cand-hip", str(hip_p),
                "--dims", dims_str,
                "--cache-dir", str(cache_dir),
            ],
            out_dir=pdir,
            logical_input_bytes=2 * (m * k + k * n),
            logical_output_bytes=2 * m * n,
        )

    def _run_formal_time_sub(cand_p: Path, mode: str, seed: int, out_j: Path) -> dict[str, Any]:
        cmd = [
            sys.executable, str(script_path),
            "--worker-formal-time",
            "--base-hip", str(n0_hip),
            "--cand-hip", str(cand_p),
            "--dims", dims_str,
            "--mode", mode,
            "--seed", str(seed),
            "--cache-dir", str(cache_dir),
            "--out-json", str(out_j),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False)
        if p.returncode != 0 or not out_j.is_file():
            raise RuntimeError(f"formal_time {mode} failed: {(p.stderr or p.stdout or '')[-600:]}")
        return json.loads(out_j.read_text(encoding="utf-8"))

    n0_res = _run_sandbox_sub(n0_hip, n0_dir)
    if n0_res.get("status") != "ok":
        raise RuntimeError(f"Base N0 failed sandbox: {n0_res}")
    n0_pmc = _run_pmc_for_node(n0_hip, out / "profiles" / "N0")
    n0_k = (n0_pmc.get("kernels") or [{}])[0]

    archive = EvolutionArchive(out / "archive.json")
    archive.register_node(
        node_id="N0",
        parent_id=None,
        hip_path=str(n0_hip),
        wall_us=n0_res["cand_median_us"],
        achieved_tflops=n0_res["achieved_tflops"],
        speedup_vs_base=1.0,
        algorithm_family="base_seed",
        summary="Initial baseline HIP MMAC seed kernel.",
        isa_summary=n0_res.get("isa_summary"),
        pmc_summary=n0_k,
    )

    roofline_route = analyze_roofline_headroom(
        operator_kind="matmul",
        dims=dims,
        current_us=n0_res["cand_median_us"],
        library_us=n0_res["torch_median_us"],
        grid_blocks=n0_k.get("grid_blocks"),
        lds_bank_conflict_pct=n0_k.get("lds_bank_conflict_pct"),
        vgpr_count=n0_k.get("vgpr") or (n0_res.get("isa_summary") or {}).get("registers", {}).get("vgpr"),
        l1_stall_pct=n0_k.get("l1_stall_pct"),
        l2_read_amplification=n0_k.get("l2_read_amplification"),
        isa_flags=(n0_res.get("isa_summary") or {}).get("isa_flags"),
    )

    model_cfg = _load_model_cfg(repo_root)
    ledger: dict[str, Any] = {"model_calls": [], "anomalies": [], "tool_calls": []}
    sandbox_used = 0
    node_seq = 0
    finished = False
    final_result: dict[str, Any] | None = None

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Target: BW1000 HCU4 FP16->FP32->FP16 MatMul `{shape_id}` ({m}x{k}x{n}).\n"
                f"Base N0 wall={n0_res['cand_median_us']} us ({n0_res['achieved_tflops']} TF), "
                f"torch.mm={n0_res['torch_median_us']} us (gap={roofline_route['gap_to_library']}x), "
                f"route={roofline_route['route_mode']}, recommended_patterns={roofline_route['recommended_pattern_tags']}.\n"
                f"Sandbox budget: {max_sandbox_iters} free-form HIP synthesis/repair iterations.\n"
                "Start by calling `inspect_target_and_archive` and `retrieve_algo_patterns`."
            ),
        },
    ]

    def _handle_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal sandbox_used, node_seq, finished, final_result
        t0 = time.time()
        try:
            if name == "inspect_target_and_archive":
                req_id = args.get("node_id") or archive.champion_id or "N0"
                node = archive.nodes.get(req_id) or archive.nodes["N0"]
                hip_text = Path(node["hip_path"]).read_text(encoding="utf-8")
                return {
                    "shape_id": shape_id,
                    "dims": [m, k, n],
                    "sandbox_budget": {"used": sandbox_used, "max": max_sandbox_iters},
                    "gfx936_microarch_card": get_compact_microarch_card(),
                    "roofline_route": roofline_route,
                    "archive_digest": archive.get_compact_digest(),
                    "inspected_node": node,
                    "inspected_hip_source": hip_text,
                }

            if name == "retrieve_algo_patterns":
                return retrieve_algo_patterns(
                    tags=list(args.get("tags") or []),
                    operator_kind=str(args.get("operator_kind") or "matmul"),
                    max_cards=2,
                )

            if name == "synthesize_and_test_hip_kernel":
                if sandbox_used >= max_sandbox_iters:
                    return {
                        "status": "sandbox_budget_exhausted",
                        "archive_digest": archive.get_compact_digest(),
                        "instruction": "Call formal_verify_and_finalize with your best verified node_id now.",
                    }
                parent_id = str(args.get("parent_node_id") or archive.champion_id or "N0")
                parent_node = archive.nodes.get(parent_id)
                if not parent_node:
                    return {"status": "error", "error": f"Unknown parent_node_id {parent_id!r}"}

                parent_src = Path(parent_node["hip_path"]).read_text(encoding="utf-8")
                hip_src = args.get("hip_source")
                edits = args.get("edits")
                if not hip_src and edits:
                    ok_p, patched, perr = apply_hip_patch(parent_src, list(edits))
                    if not ok_p:
                        return {"status": "patch_failed", "error": perr}
                    hip_src = patched
                if not hip_src or not isinstance(hip_src, str):
                    return {"status": "error", "error": "Provide either hip_source or edits"}
                if hip_src.strip() == parent_src.strip():
                    return {"status": "error", "error": "Submitted hip_source is identical to parent source"}

                sandbox_used += 1
                node_seq += 1
                nid = f"N{node_seq}"
                ndir = out / "nodes" / nid
                ndir.mkdir(parents=True, exist_ok=True)
                cand_hip = ndir / "kernel.hip"
                cand_hip.write_text(hip_src, encoding="utf-8")
                diff_txt = "".join(
                    difflib.unified_diff(
                        parent_src.splitlines(True), hip_src.splitlines(True),
                        fromfile=f"a/{parent_id}.hip", tofile=f"b/{nid}.hip",
                    )
                )
                (ndir / "mutation.diff").write_text(diff_txt, encoding="utf-8")
                algo_fam = str(args.get("algorithm_family") or "custom_hip")
                hyp = str(args.get("hypothesis") or "")

                res = _run_sandbox_sub(cand_hip, ndir)
                if res.get("status") != "ok":
                    archive.record_falsified(
                        attempt_id=nid,
                        parent_id=parent_id,
                        algorithm_family=algo_fam,
                        hypothesis=hyp,
                        outcome=f"{res.get('status')}",
                    )
                    res["attempt_id"] = nid
                    res["sandbox_budget"] = {"used": sandbox_used, "max": max_sandbox_iters}
                    return res

                prev_champ = archive.get_champion()
                prev_best_us = prev_champ["wall_us"] if prev_champ else n0_res["cand_median_us"]
                spd_vs_base = round(n0_res["cand_median_us"] / max(res["cand_median_us"], 1e-6), 4)
                spd_vs_champ = round(prev_best_us / max(res["cand_median_us"], 1e-6), 4)
                is_new_champ = res["cand_median_us"] < prev_best_us

                archive.register_node(
                    node_id=nid,
                    parent_id=parent_id,
                    hip_path=str(cand_hip),
                    wall_us=res["cand_median_us"],
                    achieved_tflops=res["achieved_tflops"],
                    speedup_vs_base=spd_vs_base,
                    algorithm_family=algo_fam,
                    summary=hyp,
                    isa_summary=res.get("isa_summary"),
                )
                if not is_new_champ:
                    archive.record_falsified(
                        attempt_id=nid,
                        parent_id=parent_id,
                        algorithm_family=algo_fam,
                        hypothesis=hyp,
                        outcome=f"slower_than_champion ({res['cand_median_us']} vs {prev_best_us} us)",
                        wall_us=res["cand_median_us"],
                    )
                return {
                    "status": "ok",
                    "node_id": nid,
                    "is_new_champion": is_new_champ,
                    "cand_median_us": res["cand_median_us"],
                    "base_median_us": n0_res["cand_median_us"],
                    "torch_median_us": res["torch_median_us"],
                    "speedup_vs_base": spd_vs_base,
                    "speedup_vs_prev_champion": spd_vs_champ,
                    "ratio_vs_torch": res["ratio_vs_torch"],
                    "achieved_tflops": res["achieved_tflops"],
                    "max_abs_err": res["max_abs_err"],
                    "isa_summary": res["isa_summary"],
                    "sandbox_budget": {"used": sandbox_used, "max": max_sandbox_iters},
                    "archive_digest": archive.get_compact_digest(),
                }

            if name == "profile_hip_node":
                nid = str(args.get("node_id") or archive.champion_id or "N0")
                node = archive.nodes.get(nid)
                if not node:
                    return {"status": "error", "error": f"Unknown node_id {nid!r}"}
                pdir = out / "profiles" / nid
                triple = _run_pmc_for_node(Path(node["hip_path"]), pdir)
                cand_k = (triple.get("kernels") or [{}])[0]
                node["pmc_core"] = cand_k
                archive.save()
                diff_card = diff_parent_vs_candidate(
                    operator_kind="matmul",
                    parent_metrics={**n0_k, "wall_us": n0_res["cand_median_us"]},
                    cand_metrics={**cand_k, "wall_us": node["wall_us"]},
                    cand_isa={"registers": node.get("isa_registers"), "isa_flags": node.get("isa_flags", [])},
                )
                return {
                    "node_id": nid,
                    "pmc_kernels": triple.get("kernels"),
                    "base_vs_node_diff": diff_card,
                }

            if name == "formal_verify_and_finalize":
                sel_id = str(args.get("selected_node_id") or archive.champion_id or "N0")
                node = archive.nodes.get(sel_id)
                if not node:
                    return {"status": "error", "error": f"Unknown selected_node_id {sel_id!r}"}
                cand_p = Path(node["hip_path"])
                t_dir = out / "formal_timing" / sel_id
                t_dir.mkdir(parents=True, exist_ok=True)

                aa = run_aa_with_stability_gate(
                    lambda att: _run_formal_time_sub(n0_hip, "aa", 2026 + att - 1, t_dir / f"000_aa_try{att}.json"),
                    max_aa_d=0.03,
                    max_rel_iqr=0.10,
                    max_attempts=3,
                    cooldown_sec=3.0,
                )
                gate_g = aa["gate_g"]
                wp_list, wt_list = [], []
                for idx, (wname, seed) in enumerate((("screen", 4001), ("confirm-1", 4002), ("confirm-2", 4003)), 1):
                    wp = _run_formal_time_sub(cand_p, "vs_parent", seed, t_dir / f"{idx:02d}_{wname}_vs_base.json")
                    wt = _run_formal_time_sub(cand_p, "vs_pytorch", seed, t_dir / f"{idx:02d}_{wname}_vs_torch.json")
                    s = wp["shapes"]["TARGET"]
                    s["window_class"] = _classify_window(s["speedup"], gate_g, max(s["ref_rel_iqr"], s["cand_rel_iqr"]))
                    wp_list.append({"window": wname, **wp})
                    wt_list.append({"window": wname, **wt})

                classes = [w["shapes"]["TARGET"]["window_class"] for w in wp_list]
                p_spds = [w["shapes"]["TARGET"]["speedup"] for w in wp_list]
                t_spds = [w["shapes"]["TARGET"]["speedup"] for w in wt_list]
                verdict = classes[0] if len(set(classes)) == 1 else "mixed"
                base_med = round(wp_list[0]["shapes"]["TARGET"]["ref_median_us"], 3)
                cand_med = round(wp_list[0]["shapes"]["TARGET"]["cand_median_us"], 3)
                torch_med = round(wt_list[0]["shapes"]["TARGET"]["ref_median_us"], 3)
                tf = round((2.0 * m * k * n) / (cand_med * 1e-6) / 1e12, 2)

                # Ensure selected node also has triple-PMC archived
                if not node.get("pmc_core"):
                    triple = _run_pmc_for_node(cand_p, out / "profiles" / sel_id)
                    node["pmc_core"] = (triple.get("kernels") or [{}])[0]
                    archive.save()

                final_result = {
                    "selected_node_id": sel_id,
                    "stop_reason": str(args.get("stop_reason") or ""),
                    "aa_calibration": {k: aa[k] for k in ("aa_d", "max_rel_iqr", "gate_g", "attempts")},
                    "window_classes": classes,
                    "three_window_verdict": verdict,
                    "base_median_us_screen": base_med,
                    "cand_median_us_screen": cand_med,
                    "torch_median_us_screen": torch_med,
                    "achieved_tflops": tf,
                    "base_over_cand_range": [round(min(p_spds), 4), round(max(p_spds), 4)],
                    "torch_over_cand_range": [round(min(t_spds), 4), round(max(t_spds), 4)],
                    "selected_node": node,
                }
                finished = True
                return {"status": "finalized", **final_result}

            return {"status": "error", "error": f"Unknown tool {name!r}"}
        except Exception as exc:
            return {"status": "tool_exception", "error": f"{type(exc).__name__}: {exc}"[:600]}
        finally:
            ledger["tool_calls"].append({"name": name, "elapsed_sec": round(time.time() - t0, 2)})

    for step in range(1, max_turns + 1):
        if finished:
            break
        msg = _call_model(model_cfg=model_cfg, messages=messages, ledger=ledger, step=step)
        messages.append(msg)
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            if archive.champion_id and archive.champion_id != "N0":
                messages.append(
                    {
                        "role": "user",
                        "content": f"Please call `formal_verify_and_finalize(selected_node_id={archive.champion_id!r}, stop_reason=...)` to formally verify and finish.",
                    }
                )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": "Continue using tools (`synthesize_and_test_hip_kernel` or `formal_verify_and_finalize`).",
                    }
                )
            continue
        for tc in tcalls:
            fn = tc.get("function") or {}
            tname = fn.get("name", "")
            try:
                targs = json.loads(fn.get("arguments") or "{}")
            except Exception:
                targs = {}
            tresp = _handle_tool(tname, targs)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{step}"),
                    "name": tname,
                    "content": json.dumps(tresp, ensure_ascii=False),
                }
            )

    if not finished:
        # Auto-finalize champion so no work is ever lost
        champ = archive.champion_id or "N0"
        _handle_tool("formal_verify_and_finalize", {"selected_node_id": champ, "stop_reason": "auto_finalized_at_max_turns"})

    summary = {
        "out": str(out),
        "shape_id": shape_id,
        "dims": [m, k, n],
        "roofline_route": roofline_route,
        "archive": archive.get_compact_digest(top_k=10),
        "final_verification": final_result,
        "cost": {
            "model_requests": len(ledger["model_calls"]),
            "tool_calls": len(ledger["tool_calls"]),
            "sandbox_iters_used": sandbox_used,
            "total_tokens": sum(int(c.get("total_tokens") or 0) for c in ledger["model_calls"]),
            "model_wall_sec": round(sum(float(c.get("elapsed_sec") or 0.0) for c in ledger["model_calls"]), 2),
            "anomalies": len(ledger["anomalies"]),
        },
    }
    _save_json(out / "run_summary.json", summary)
    _save_json(out / "model_ledger.json", ledger)
    _save_json(out / "trajectory.json", messages)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--base-hip", type=Path)
    ap.add_argument("--cand-hip", type=Path)
    ap.add_argument("--shape-id", default="TARGET")
    ap.add_argument("--dims", default="64,1024,512")
    ap.add_argument("--repo-root", type=Path, default=Path("/srv/shaowenjie-storage/hlk"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/srv/shaowenjie-storage/hlk-learning/week5-opt-engine/hip_cache"))
    ap.add_argument("--save-dir", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--mode", default="vs_parent")
    ap.add_argument("--seed", type=int, default=4001)
    ap.add_argument("--max-sandbox-iters", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--worker-sandbox", action="store_true")
    ap.add_argument("--worker-formal-time", action="store_true")
    ap.add_argument("--worker-profile", action="store_true")
    args = ap.parse_args()

    dims = tuple(int(x) for x in args.dims.split(","))
    if args.worker_sandbox:
        res = _worker_sandbox(args.base_hip, args.cand_hip, dims, args.cache_dir, args.save_dir)
        _save_json(args.out_json, res)
        return 0
    if args.worker_formal_time:
        res = _worker_formal_time(args.base_hip, args.cand_hip, dims, args.mode, args.seed, args.cache_dir)
        _save_json(args.out_json, res)
        return 0
    if args.worker_profile:
        return _worker_profile(args.cand_hip, dims, args.cache_dir)

    summary = run_evolution_session(
        out_dir=args.out,
        base_hip_path=args.base_hip,
        shape_id=args.shape_id,
        dims=dims,
        repo_root=args.repo_root,
        cache_dir=args.cache_dir,
        max_sandbox_iters=args.max_sandbox_iters,
        max_turns=args.max_turns,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
