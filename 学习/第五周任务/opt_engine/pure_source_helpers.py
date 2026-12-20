"""Shared pure-TileLang source optimization helpers for Week 5 runners.

Supports `--session-mode pure_source --target-shape <shape_id>` with:
- Pure TileLang DSL boundary enforcement (no inline HIP C++ / no template composers)
- Surgical search/replace patching (`patch_candidate_source`)
- Structured numerical failure diagnostics for bounded self-repair (max 2 turns)
- Compact per-shape hardware health cards supporting A/B/C ablation arms
"""
from __future__ import annotations

import ast
import re
from typing import Any, Mapping

from .bottleneck_analyzer import analyze_kernel_bottleneck

FORBIDDEN_NATIVE_BYPASS_TOKENS = (
    "load_inline",
    "cpp_extension",
    "hip_direct_backend",
    "compose_hip_",
    "__global__",
)

FORBIDDEN_IMPORTS = {
    "ctypes",
    "subprocess",
}


def check_pure_tilelang_boundary(source: str) -> list[str]:
    """Enforce that candidate source is genuine pure TileLang Python DSL."""
    errors: list[str] = []
    text = source or ""

    if "@T.prim_func" not in text and "T.prim_func" not in text:
        errors.append(
            "pure_tilelang_required: candidate must define at least one @T.prim_func TileLang kernel"
        )
    if "tilelang.compile" not in text:
        errors.append(
            "pure_tilelang_required: candidate must compile its kernel(s) with tilelang.compile(...)"
        )

    for tok in FORBIDDEN_NATIVE_BYPASS_TOKENS:
        if tok in text:
            errors.append(
                f"pure_tilelang_violation: forbidden native/inline HIP bypass token '{tok}' detected; "
                "all optimizations must be written in TileLang Python DSL"
            )

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return errors

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    errors.append(
                        f"pure_tilelang_violation at line {node.lineno}: import '{alias.name}' is forbidden in pure TileLang mode"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_IMPORTS or "cpp_extension" in node.module:
                errors.append(
                    f"pure_tilelang_violation at line {node.lineno}: from '{node.module}' import is forbidden in pure TileLang mode"
                )
    return errors


def apply_source_patches(
    base_source: str,
    edits: list[Mapping[str, Any]],
) -> tuple[bool, str, list[str]]:
    """Apply surgical search/replace edits sequentially to `base_source`.

    Each edit requires non-empty `target` (exact substring match) and `replacement`.
    Fails atomically with diagnostic messages if any target is missing or ambiguous.
    """
    if not isinstance(edits, list) or not edits:
        return False, base_source, ["edits must be a non-empty list of {target, replacement} objects"]

    cur = base_source
    errors: list[str] = []
    for idx, edit in enumerate(edits):
        if not isinstance(edit, Mapping):
            errors.append(f"edit[{idx}] must be an object with 'target' and 'replacement'")
            continue
        target = edit.get("target")
        replacement = edit.get("replacement")
        replace_all = bool(edit.get("replace_all", False))
        if not isinstance(target, str) or not target:
            errors.append(f"edit[{idx}].target must be a non-empty string")
            continue
        if not isinstance(replacement, str):
            errors.append(f"edit[{idx}].replacement must be a string")
            continue
        count = cur.count(target)
        if count == 0:
            preview = target.splitlines()[0][:80] if target.splitlines() else target[:80]
            errors.append(f"edit[{idx}].target not found in base source (starts with: {preview!r})")
            continue
        if count > 1 and not replace_all:
            errors.append(
                f"edit[{idx}].target matched {count} times; provide more surrounding context or set replace_all=true"
            )
            continue
        cur = cur.replace(target, replacement) if replace_all else cur.replace(target, replacement, 1)

    if errors:
        return False, base_source, errors
    if cur == base_source:
        return False, base_source, ["edits produced no change relative to base source"]
    return True, cur, []


def diagnose_tensor_mismatch(
    *,
    case_name: str,
    got_tensor: Any,
    ref_tensor: Any,
    atol: float,
    rtol: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact, actionable numerical mismatch diagnostics for self-repair."""
    import torch

    got_f = got_tensor.detach().float()
    ref_f = ref_tensor.detach().float()
    diag: dict[str, Any] = {
        "case": case_name,
        "shape": list(ref_f.shape),
        "atol": atol,
        "rtol": rtol,
    }
    if extra:
        diag.update(dict(extra))

    if not bool(torch.isfinite(got_f).all().item()):
        bad_mask = ~torch.isfinite(got_f)
        bad_idx = torch.nonzero(bad_mask, as_tuple=False)[0].tolist()
        diag.update({
            "pattern_hint": "non_finite_nan_or_inf",
            "first_bad_coord": bad_idx,
            "got_val": str(got_f[tuple(bad_idx)].item()),
            "ref_val": float(ref_f[tuple(bad_idx)].item()),
            "bad_elements": int(bad_mask.sum().item()),
        })
        return diag

    diff = (got_f - ref_f).abs()
    tol = atol + rtol * ref_f.abs()
    bad_mask = diff > tol
    bad_count = int(bad_mask.sum().item())
    total_count = int(ref_f.numel())
    max_abs = float(diff.max().item()) if total_count > 0 else 0.0

    flat_max_idx = int(diff.argmax().item()) if total_count > 0 else 0
    max_coord = list(torch.unravel_index(torch.tensor(flat_max_idx), ref_f.shape))
    max_coord = [int(x.item()) for x in max_coord]
    first_bad = (
        [int(v) for v in torch.nonzero(bad_mask, as_tuple=False)[0].tolist()]
        if bad_count > 0
        else max_coord
    )

    got_v = float(got_f[tuple(first_bad)].item())
    ref_v = float(ref_f[tuple(first_bad)].item())

    # Heuristic pattern classification
    pattern = "general_numerical_mismatch"
    if float(got_f.abs().max().item()) == 0.0 and float(ref_f.abs().max().item()) > 1e-4:
        pattern = "all_zero_output_missing_store_or_accum"
    elif abs(got_v) < 1e-7 and abs(ref_v) > 1e-3:
        pattern = "zero_at_bad_coord_possible_missing_tail_or_row_coverage"
    elif abs(ref_v) > 1e-3:
        ratio = got_v / ref_v
        if 1.95 <= ratio <= 2.05:
            pattern = "approx_2x_double_accumulation_or_duplicate_loop_iteration"
        elif 0.45 <= ratio <= 0.55:
            pattern = "approx_0.5x_missing_half_reduction_or_half_k_tiles"
        elif got_f.ndim == 2 and got_f.shape[0] == got_f.shape[1] and float((got_f.T - ref_f).abs().max().item()) <= atol:
            pattern = "output_transposed_bm_bn_or_i_j_swapped"
    if "tail" in case_name.lower() or "non32k" in case_name.lower() or "odd" in case_name.lower():
        if pattern == "general_numerical_mismatch":
            pattern = "tail_or_non_divisible_boundary_error"

    diag.update({
        "max_abs_err": round(max_abs, 6),
        "bad_elements": bad_count,
        "total_elements": total_count,
        "first_bad_coord": first_bad,
        "first_bad_got": round(got_v, 6),
        "first_bad_ref": round(ref_v, 6),
        "max_err_coord": max_coord,
        "pattern_hint": pattern,
    })
    return diag


def build_per_shape_health_card(
    *,
    operator_kind: str,
    shape_id: str,
    dims: Mapping[str, int],
    parent_wall_us: float,
    pytorch_wall_us: float | None,
    pmc_kernel: Mapping[str, Any] | None,
    hip_audit: Mapping[str, Any] | None = None,
    isa_summary: Mapping[str, Any] | None = None,
    ablation_arm: str = "hw_profile_skill",
) -> dict[str, Any]:
    """Build a compact per-shape hardware health card tailored to the ablation arm.

    - `wall_only` (Arm A): only shape + wall_us (and pytorch_wall_us).
    - `hw_profile` (Arm B) & `hw_profile_skill` (Arm C): full objective hardware card.
    """
    base_card: dict[str, Any] = {
        "shape_id": shape_id,
        "dims": dict(dims),
        "parent_wall_us": round(float(parent_wall_us), 3),
        "pytorch_wall_us": round(float(pytorch_wall_us), 3) if pytorch_wall_us is not None else None,
        "gap_vs_pytorch": (
            round(float(parent_wall_us) / float(pytorch_wall_us), 3)
            if (pytorch_wall_us is not None and pytorch_wall_us > 0)
            else None
        ),
    }
    if ablation_arm == "wall_only":
        base_card["visibility_note"] = "Arm A (wall_only): hardware PMC/ISA/Skill diagnostics hidden for ablation control."
        return base_card

    k = dict(pmc_kernel or {})
    grid_blocks = k.get("grid_blocks")
    wg_size = k.get("workgroup_size")
    kernel_us = k.get("kernel_us")
    vgpr = k.get("vgpr")
    sgpr = k.get("sgpr")
    lds_bytes = k.get("lds_bytes")
    scratch_bytes = k.get("scratch_bytes")

    elements_per_block = None
    eff_bw_gbs = None
    if operator_kind == "reduce_sum":
        m = int(dims.get("m", 1))
        n = int(dims.get("n", 1))
        if grid_blocks and grid_blocks > 0:
            elements_per_block = int(round((m * n) / grid_blocks))
        logical_bytes = (m * n + m) * 4
        if kernel_us and kernel_us > 0:
            eff_bw_gbs = round(logical_bytes / (kernel_us * 1e-6) / 1e9, 2)
    elif operator_kind == "matmul":
        m = int(dims.get("m", 1))
        kk = int(dims.get("k", 1))
        n = int(dims.get("n", 1))
        logical_bytes = (m * kk + kk * n + m * n) * 2
        if kernel_us and kernel_us > 0:
            eff_bw_gbs = round(logical_bytes / (kernel_us * 1e-6) / 1e9, 2)

    diag = analyze_kernel_bottleneck(
        operator_kind=operator_kind,
        wall_us=float(parent_wall_us),
        kernel_us=float(kernel_us) if kernel_us is not None else None,
        grid_blocks=int(grid_blocks) if grid_blocks is not None else None,
        workgroup_size=int(wg_size) if wg_size is not None else None,
        vgpr_count=int(vgpr) if vgpr is not None else None,
        sgpr_count=int(sgpr) if sgpr is not None else None,
        lds_bytes=int(lds_bytes) if lds_bytes is not None else None,
        scratch_bytes=int(scratch_bytes) if scratch_bytes is not None else None,
        alu_pct=k.get("alu_pct"),
        lds_bank_conflict_pct=k.get("lds_bank_conflict_pct"),
        l1_stall_pct=k.get("l1_stall_pct"),
        l2_hit_pct=k.get("l2_hit_pct"),
        l2_read_amplification=k.get("l2_read_amplification"),
        global_vec_loads=(hip_audit or {}).get("global_vec_load_count"),
        allreduce_count=(hip_audit or {}).get("allreduce_count"),
        mmac_call_count=(hip_audit or {}).get("mmac_call_count"),
        isa_summary=isa_summary,
        pure_tilelang=True,
        elements_per_block=elements_per_block,
    )

    base_card.update({
        "launch_and_parallelism": {
            "kernel_us": kernel_us,
            "kernel_wall_ratio": diag["timing_breakdown"]["kernel_wall_ratio"],
            "grid_blocks": grid_blocks,
            "blocks_per_cu_80": round(grid_blocks / 80.0, 2) if grid_blocks is not None else None,
            "workgroup_size": wg_size,
            "waves_per_block": (wg_size + 63) // 64 if wg_size else None,
            "elements_per_block": elements_per_block,
        },
        "resources_and_residency": {
            "vgpr": vgpr,
            "sgpr": sgpr,
            "agpr": 0,
            "lds_bytes": lds_bytes,
            "scratch_bytes": scratch_bytes,
            "theoretical_max_waves_per_cu": diag["theoretical_limits"]["theoretical_max_waves_per_cu"],
            "theoretical_max_blocks_per_cu": diag["theoretical_limits"]["theoretical_max_blocks_per_cu"],
            "occupancy_limiter": diag["theoretical_limits"]["occupancy_limiter"],
        },
        "memory_and_sync_pmc": {
            "eff_bw_GBs_logical": eff_bw_gbs,
            "alu_pct": k.get("alu_pct"),
            "lds_bank_conflict_pct": k.get("lds_bank_conflict_pct"),
            "l1_stall_pct": k.get("l1_stall_pct"),
            "l2_hit_pct": k.get("l2_hit_pct"),
            "l2_read_amplification": k.get("l2_read_amplification"),
            "l2_write_amplification": k.get("l2_write_amplification"),
            "measured_dram_bytes": None,
            "measured_occupancy": None,
        },
        "compiled_code_audit": {
            "global_vec_loads": (hip_audit or {}).get("global_vec_load_count"),
            "allreduce_count": (hip_audit or {}).get("allreduce_count"),
            "syncthreads_count": (hip_audit or {}).get("syncthreads_count"),
            "mmac_call_count": (hip_audit or {}).get("mmac_call_count"),
            "isa_global_load_wide_ratio": ((isa_summary or {}).get("global_load") or {}).get("wide_ratio"),
            "isa_lds_read_wide_ratio": ((isa_summary or {}).get("lds_read") or {}).get("wide_ratio"),
            "isa_v_mmac_count": (isa_summary or {}).get("v_mmac_count"),
        },
        "bottleneck_diagnosis": {
            "primary_bottleneck": diag["primary_bottleneck"],
            "bottlenecks": diag["bottlenecks"],
            "prescriptions": diag["prescriptions"],
            "forbidden_actions": diag["forbidden_actions"],
        },
    })
    return base_card


def extract_tilelang_hip_source(fn: Any, mod: Any = None) -> str:
    """Extract compiled HIP source from a TileLang kernel or multi-stage Python closure."""
    parts: list[str] = []
    seen_ids: set[int] = set()

    def _collect(obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 3 or id(obj) in seen_ids:
            return
        seen_ids.add(id(obj))
        if hasattr(obj, "get_kernel_source") and callable(obj.get_kernel_source):
            try:
                src = str(obj.get_kernel_source() or "").strip()
                if src:
                    parts.append(src)
            except Exception:
                pass
            return
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    _collect(cell.cell_contents, depth + 1)
                except ValueError:
                    pass
        if isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item, depth + 1)
        elif isinstance(obj, dict):
            for item in obj.values():
                _collect(item, depth + 1)

    _collect(fn)
    if parts:
        return "\n\n// --- next stage ---\n\n".join(parts)
    if mod is not None and hasattr(mod, "HIP_SOURCE"):
        return str(getattr(mod, "HIP_SOURCE") or "")
    return f"wrapper:{type(fn).__name__}"


def validate_pure_source_causal_chain(
    proposal: Mapping[str, Any],
    *,
    ablation_arm: str = "hw_profile_skill",
) -> list[str]:
    """Validate structured hardware->strategy->edit->expected-delta causal fields."""
    errors: list[str] = []
    if ablation_arm == "wall_only":
        # Arm A only sees wall_us so do not force Skill strategy citation.
        for field in ("bottleneck_hypothesis", "expected_metric_change", "falsification"):
            val = proposal.get(field)
            if not isinstance(val, str) or len(val.strip()) < 8:
                errors.append(f"missing or too-short required field '{field}'")
        return errors

    for field in ("bottleneck_hypothesis", "selected_skill_strategy", "expected_metric_change", "falsification"):
        val = proposal.get(field)
        if not isinstance(val, str) or len(val.strip()) < 8:
            errors.append(f"missing or too-short required field '{field}'")
    return errors
