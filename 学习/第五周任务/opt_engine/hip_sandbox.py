"""Free-form native HIP C++ synthesis & fast self-repair sandbox for BW1000 (gfx936).

Allows an autonomous optimization Agent to directly author or patch native HIP C++
kernels (e.g., Split-K, Stream-K, Ping-Pong register scheduling, XOR-swizzled LDS,
warp-shuffle epilogues) with:
1. Strict anti-cheat static preflight (blocks rocBLAS/hipBLAS/torch::mm fallbacks).
2. Compact compiler error extraction (exact cuda.hip line + surrounding 5 lines).
3. Fast 2-seed correctness + first-error diagnostic (NaN/zeros/transposed/partial-K).
4. Automatic real gfx936 ISA extraction (`vgpr`, `sgpr`, `scratch`, wide ratios).
5. Fast interleaved timing vs parent & PyTorch (decoupled from formal 3-window budget).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

from opt_engine.isa_analyzer import compile_and_analyze_hip_isa

FORBIDDEN_HIP_PATTERNS: list[tuple[str, str]] = [
    (r"#\s*include\s*[<\"](?:rocblas|hipblas|rocsolver|miopen|ck/)", "vendor_blas_include_forbidden"),
    (r"\b(?:rocblas_|hipblas_|hipblasLt)\w+", "vendor_blas_call_forbidden"),
    (r"\b(?:torch|at)::(?:mm|matmul|bmm|addmm|einsum|sum|mean|softmax|layer_norm|rms_norm)\b", "torch_library_fallback_forbidden"),
    (r"\.(?:mm|matmul|bmm|sum|softmax)\s*\(", "tensor_method_fallback_forbidden"),
    (r"\b(?:system|popen|execv|execl|fork|dlopen)\s*\(", "os_exec_forbidden"),
    (r"\bstd::(?:ifstream|ofstream|fstream)\b|\bfopen\s*\(", "file_io_forbidden"),
]

DTK2504_UNSUPPORTED_HIP_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b__ldcg\s*\(",
        "dtk2504_no_ldcg: DTK 25.04 HIP lacks __ldcg(); use 2-kernel Split-K (kernel boundary flushes vL1D) or atomicAdd",
    ),
    (
        r"\b__shfl(?:_xor|_up|_down)?\s*\(\s*acc\s*\[[^\]]+\]\s*\[[^\]]+\]\s*,",
        "dtk2504_shfl_scalar_only: DTK 25.04 HIP __shfl/_xor only accepts scalar float/int (e.g. acc[i][j][e]), NOT float4_t",
    ),
]


def validate_freeform_hip_source(
    hip_source: str,
    *,
    entry_function: str = "hip_mmac_gemm_fp16",
    require_mmac: bool = False,
) -> tuple[bool, list[str]]:
    """Static safety and anti-cheat check for free-form HIP C++ kernel source."""
    errors: list[str] = []
    src = hip_source or ""
    if len(src.strip()) < 80:
        return False, ["hip_source is empty or too short"]

    for pat, label in FORBIDDEN_HIP_PATTERNS:
        m = re.search(pat, src)
        if m:
            errors.append(f"{label}: matched {m.group(0)!r}")

    for pat, label in DTK2504_UNSUPPORTED_HIP_PATTERNS:
        m = re.search(pat, src)
        if m:
            errors.append(f"{label} (matched {m.group(0)!r})")

    if "__global__" not in src:
        errors.append("missing_device_kernel: source must define at least one __global__ HIP kernel")

    if not re.search(rf"\bvoid\s+{re.escape(entry_function)}\s*\(", src):
        errors.append(f"missing_entry_function: source must define `void {entry_function}(...)`")

    if require_mmac:
        if not re.search(r"(?:__builtin_(?:amdgcn|hcu)_mmac_|v_mmac_)", src):
            errors.append("missing_mmac_builtin: matmul kernel must invoke __builtin_amdgcn_mmac_f32_16x16x16f16")

    return (len(errors) == 0), errors


def apply_hip_patch(base_source: str, edits: list[dict[str, str]]) -> tuple[bool, str, str]:
    """Apply exact target->replacement edits to a parent HIP source cleanly."""
    cur = base_source
    for idx, ed in enumerate(edits):
        tgt = ed.get("target", "")
        rep = ed.get("replacement", "")
        if not tgt:
            return False, cur, f"edit[{idx}] has empty target"
        cnt = cur.count(tgt)
        if cnt == 0:
            return False, cur, f"edit[{idx}] target not found in parent source (first 80 chars: {tgt[:80]!r})"
        if cnt > 1:
            return False, cur, f"edit[{idx}] target matched {cnt} times; include more surrounding lines"
        cur = cur.replace(tgt, rep, 1)
    return True, cur, ""


def extract_compact_hipcc_errors(
    raw_error: str,
    hip_source: str,
    max_errors: int = 4,
    compiled_hip_path: Path | None = None,
) -> dict[str, Any]:
    """Extract exact line-numbered hipcc errors + 5-line source snippet (zero line-offset)."""
    if compiled_hip_path is not None and compiled_hip_path.is_file():
        src_lines = compiled_hip_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        src_lines = hip_source.splitlines()
    matches = re.findall(r"(?:cuda\.hip|kernel\.hip):(\d+):(\d+):\s*(error:[^\n]+)", raw_error)
    parsed: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for ln_s, col_s, msg in matches:
        ln = int(ln_s)
        key = (ln, msg.strip())
        if key in seen:
            continue
        seen.add(key)
        lo = max(1, ln - 2)
        hi = min(len(src_lines), ln + 2)
        snippet = [f"{i}: {src_lines[i - 1]}" for i in range(lo, hi + 1)]
        parsed.append({"line": ln, "col": int(col_s), "message": msg.strip(), "snippet": snippet})
        if len(parsed) >= max_errors:
            break
    if not parsed:
        return {"errors": [], "raw_tail": (raw_error or "")[-700:]}
    return {"errors": parsed}


def diagnose_numerical_mismatch(actual_2d, expected_2d, atol: float, rtol: float) -> dict[str, Any]:
    """Produce a compact, actionable numerical failure diagnosis for LLM self-repair."""
    import torch

    act = actual_2d.float()
    exp = expected_2d.float()
    if not torch.isfinite(act).all():
        nan_cnt = int(torch.isnan(act).sum().item())
        inf_cnt = int(torch.isinf(act).sum().item())
        return {"pattern": "nan_or_inf", "nan_count": nan_cnt, "inf_count": inf_cnt}

    max_act = float(act.abs().max().item())
    if max_act == 0.0 and float(exp.abs().max().item()) > 0.0:
        return {"pattern": "all_zeros", "hint": "Output tensor C is all zeros (kernel did not launch, exited early, or wrote wrong pointer)."}

    err = (act - exp).abs()
    tol = atol + rtol * exp.abs()
    bad_mask = err > tol
    bad_count = int(bad_mask.sum().item())
    total = int(act.numel())
    max_abs = float(err.max().item())

    # Locate first mismatch coordinates
    bad_idx = bad_mask.nonzero(as_tuple=False)
    first_r, first_c = int(bad_idx[0, 0].item()), int(bad_idx[0, 1].item())
    a_val = float(act[first_r, first_c].item())
    e_val = float(exp[first_r, first_c].item())

    # Check common structural bugs (exact scale factor -> Split-K/K-loop factor; zero region -> grid/tail bug)
    ratio = round(a_val / e_val, 4) if abs(e_val) > 1e-6 else None
    zero_frac = float((act == 0.0).float().mean().item())
    if zero_frac > 0.25:
        pattern = "partial_zero_output"
        hint = f"{zero_frac*100:.1f}% of output is exact zero; check grid dimensions, block bounds, or Split-K merge coverage."
    elif ratio is not None and (0.05 < abs(ratio) < 0.95 or abs(ratio) > 1.15):
        pattern = "scale_or_partial_k_sum"
        hint = f"At ({first_r},{first_c}) actual/expected={ratio}; check K-loop stride, Split-K slice bounds, or missing reduction merge."
    else:
        pattern = "indexing_or_layout_mismatch"
        hint = f"First mismatch at ({first_r},{first_c}): actual={a_val:.5g} vs expected={e_val:.5g}; check LDS/swizzle or epilogue lane mapping."

    return {
        "pattern": pattern,
        "bad_fraction": round(bad_count / max(total, 1), 4),
        "max_abs_err": round(max_abs, 6),
        "first_mismatch": {"row": first_r, "col": first_c, "actual": round(a_val, 6), "expected": round(e_val, 6)},
        "hint": hint,
    }


def run_coordinate_microscope_probe(
    cand_fn,
    target_dims: tuple[int, int, int],
) -> dict[str, Any]:
    """Run fast deterministic coordinate & tail-K probes to pinpoint exact indexing bugs."""
    import torch

    m, k, n = target_dims
    probe: dict[str, Any] = {}
    try:
        # 1) Identity-B coordinate probe on (m, k, n) — checks transpose, lane_g shuffle, and tile offset
        # Use target dims directly so kernels with fixed BM/BN/BK assumptions never crash on tiny shapes.
        # Encode unique values inside the first 16x16 tile: A[r, c] = (r + 1) * 0.25 + (c + 1) * 0.015625 (exact in FP16!)
        # With B = Identity on min(k, n), C[r, c] MUST equal A[r, c] for r < 16, c < 16!
        a_id = torch.zeros((m, k), device="cuda", dtype=torch.float16)
        b_id = torch.zeros((k, n), device="cuda", dtype=torch.float16)
        side = min(16, m, k, n)
        for r in range(side):
            for c in range(side):
                a_id[r, c] = (r + 1) * 0.25 + (c + 1) * 0.015625
        idx = torch.arange(min(k, n), device="cuda")
        b_id[idx, idx] = 1.0
        c_id = torch.empty((m, n), device="cuda", dtype=torch.float16)
        cand_fn(a_id, b_id, c_id)
        torch.cuda.synchronize()

        sub_c = c_id[:side, :side].float().cpu()
        sub_a = a_id[:side, :side].float().cpu()
        id_err = float((sub_c - sub_a).abs().max().item())
        tr_err = float((sub_c - sub_a.T).abs().max().item())

        if id_err <= 1e-3:
            probe["identity_16x16"] = "pass"
        elif tr_err <= 1e-3:
            probe["identity_16x16"] = "TRANSPOSED_OUTPUT: C[:16,:16] == A[:16,:16].T (swap row/col in epilogue or A/B operands)"
        else:
            # Inspect row 0 across cols 0..15 to detect exact warp_shuffle lane_g permutation
            row0_c = sub_c[0, :side].tolist()
            row0_a = sub_a[0, :side].tolist()
            col_map = []
            for v in row0_c:
                best_j = min(range(side), key=lambda j: abs(row0_a[j] - v))
                col_map.append(best_j if abs(row0_a[best_j] - v) <= 2e-3 else -1)
            probe["identity_16x16"] = "mismatch"
            probe["row0_col_map_0_to_15"] = col_map
            if sorted(col_map) == list(range(side)) and col_map != list(range(side)):
                probe["diagnosis_hint"] = (
                    f"Exact column permutation inside 16-col tile: row0_col_map={col_map}. "
                    "Fix warp_shuffle_epilogue lane_g mapping or use hlk_gfx936::warp_shuffle_store_c_fp16!"
                )
            elif all(v == 0.0 for v in row0_c):
                probe["diagnosis_hint"] = "First 16x16 output tile is all zeros; check CTA swizzle, block bounds, or Split-K merge."
            else:
                probe["diagnosis_hint"] = (
                    f"Tile (0,0) corrupted (id_err={id_err:.4f}, row0_col_map={col_map}); "
                    "check A_lds/B_lds swizzle write-vs-read formula or k4 indexing."
                )

        # 2) Tail-K probe: only last 16 K elements are 0.25 -> expected C = 16 * 0.0625 = 1.0 everywhere
        if k >= 32:
            a_tk = torch.zeros((m, k), device="cuda", dtype=torch.float16)
            b_tk = torch.zeros((k, n), device="cuda", dtype=torch.float16)
            a_tk[:, k - 16 :] = 0.25
            b_tk[k - 16 :, :] = 0.25
            c_tk = torch.empty((m, n), device="cuda", dtype=torch.float16)
            cand_fn(a_tk, b_tk, c_tk)
            torch.cuda.synchronize()
            tk_mean = float(c_tk[:side, :side].float().mean().item())
            if abs(tk_mean - 1.0) <= 5e-2:
                probe["tail_k16_probe"] = "pass"
            elif abs(tk_mean) <= 5e-2:
                probe["tail_k16_probe"] = "DROPPED_TAIL_K16: last 16 K slices produced 0.0 (check num_k loop bound or Split-K last slice)"
            else:
                probe["tail_k16_probe"] = f"WRONG_TAIL_K16: expected 1.0 got mean={tk_mean:.4f} (check K-step stride / prefetch fence)"
    except Exception as exc:
        probe["probe_error"] = str(exc)[:200]
    return probe


def compile_and_sandbox_test_mmac(
    hip_source: str,
    *,
    target_dims: tuple[int, int, int],
    parent_fn,
    cache_dir: Path,
    save_dir: Path,
    extra_check_dims: list[tuple[int, int, int]] | None = None,
    atol: float = 5e-3,
    rtol: float = 5e-3,
    reps: int = 25,
) -> dict[str, Any]:
    """Compile free-form HIP FP16 MMAC kernel, check correctness + ISA + fast paired timing."""
    import torch
    from torch.utils.cpp_extension import load_inline

    ok, errs = validate_freeform_hip_source(hip_source, entry_function="hip_mmac_gemm_fp16", require_mmac=True)
    if not ok:
        return {"status": "preflight_rejected", "errors": errs}

    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "kernel.hip").write_text(hip_source, encoding="utf-8")

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    h = hashlib.sha256(f"{arch}:{hip_source}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_synth_mmac_{h}"
    bdir = cache_dir / ext_name
    bdir.mkdir(parents=True, exist_ok=True)

    extra_includes = [
        str(p)
        for p in (
            Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"),
            Path(__file__).resolve().parent,
        )
        if p.is_dir()
    ]
    t_c0 = time.perf_counter()
    try:
        mod = load_inline(
            name=ext_name,
            cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
            cuda_sources=hip_source,
            functions=["hip_mmac_gemm_fp16"],
            extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
            extra_include_paths=extra_includes,
            build_directory=str(bdir),
            verbose=False,
        )
        cand_fn = mod.hip_mmac_gemm_fp16
    except Exception as exc:
        return {
            "status": "compile_failed",
            "compile_sec": round(time.perf_counter() - t_c0, 2),
            "compiler_diagnosis": extract_compact_hipcc_errors(
                str(exc), hip_source, compiled_hip_path=bdir / "cuda.hip"
            ),
        }
    compile_sec = round(time.perf_counter() - t_c0, 2)

    # 2-seed correctness on target_dims + extra_check_dims
    m, k, n = target_dims
    check_list = [(m, k, n, 2026), (m, k, n, 2027)]
    for em, ek, en in (extra_check_dims or []):
        check_list.append((em, ek, en, 2028))

    max_err_overall = 0.0
    for cm, ck, cn, seed in check_list:
        torch.manual_seed(seed)
        a = torch.randn((cm, ck), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((ck, cn), device="cuda", dtype=torch.float16) * 0.1
        a_orig, b_orig = a.clone(), b.clone()
        c = torch.empty((cm, cn), device="cuda", dtype=torch.float16)
        try:
            cand_fn(a, b, c)
            torch.cuda.synchronize()
        except Exception as exc:
            return {"status": "runtime_failed", "compile_sec": compile_sec, "error": str(exc)[-500:]}

        if not torch.equal(a, a_orig) or not torch.equal(b, b_orig):
            return {"status": "correctness_failed", "compile_sec": compile_sec, "diagnosis": {"pattern": "input_mutated"}}

        ref = (a_orig.float() @ b_orig.float()).half()
        err = (c.float() - ref.float()).abs()
        tol = atol + rtol * ref.float().abs()
        cur_max = float(err.max().item()) if torch.isfinite(c).all() else float("inf")
        if not torch.isfinite(c).all() or bool((err > tol).any().item()):
            diag = diagnose_numerical_mismatch(c, ref, atol=atol, rtol=rtol)
            diag["microscope"] = run_coordinate_microscope_probe(cand_fn, (cm, ck, cn))
            return {
                "status": "correctness_failed",
                "compile_sec": compile_sec,
                "failed_dims": [cm, ck, cn],
                "diagnosis": diag,
            }
        max_err_overall = max(max_err_overall, cur_max)

    # Real gfx936 ISA analysis
    isa = compile_and_analyze_hip_isa(
        hip_source,
        operator_kind="matmul",
        include_dirs=extra_includes,
        save_asm_path=save_dir / "compiled.s",
    )

    # Fast interleaved timing on target_dims (with normal output allocation, matching official boundary!)
    torch.manual_seed(2026)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((k, n), device="cuda", dtype=torch.float16) * 0.1

    def call_parent():
        out = torch.empty((m, n), device="cuda", dtype=torch.float16)
        parent_fn(a, b, out)
        return out

    def call_cand():
        out = torch.empty((m, n), device="cuda", dtype=torch.float16)
        cand_fn(a, b, out)
        return out

    def call_torch():
        return torch.mm(a, b)

    for _ in range(5):
        call_parent()
        call_cand()
        call_torch()
    torch.cuda.synchronize()

    p_g, c_g, t_g = [], [], []
    groups = 5
    for g in range(groups):
        seq = [("p", call_parent, p_g), ("c", call_cand, c_g), ("t", call_torch, t_g)]
        if g % 2 == 1:
            seq.reverse()
        for _, fn, bucket in seq:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            bucket.append((t1 - t0) / 1000.0 / reps)

    p_med = float(statistics.median(p_g))
    c_med = float(statistics.median(c_g))
    t_med = float(statistics.median(t_g))
    tflops = (2.0 * m * k * n) / (c_med * 1e-6) / 1e12

    return {
        "status": "ok",
        "compile_sec": compile_sec,
        "max_abs_err": round(max_err_overall, 6),
        "target_dims": [m, k, n],
        "parent_median_us": round(p_med, 3),
        "cand_median_us": round(c_med, 3),
        "torch_median_us": round(t_med, 3),
        "speedup_vs_parent": round(p_med / c_med, 4),
        "ratio_vs_torch": round(t_med / c_med, 4),
        "achieved_tflops": round(tflops, 2),
        "isa_summary": isa,
        "hip_path": str(save_dir / "kernel.hip"),
    }
