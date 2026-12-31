"""Gate 0 deterministic static verifier for BW1000 (gfx936) multi-shape HIP kernels.

Catches ABI breakage, CUDA/CDNA dialect hallucinations, Wave32 half-reduction
bugs, const-input mutation, single-shape hardcoding, and invalid launch specs
in milliseconds on CPU before hipcc or GPU execution.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from optimization.hip_multishape import ABIContract, HIPRegimeVariant, classify_operator_shape

_PLACEHOLDER_PATTERNS = (
    (re.compile(r"\.\.\."), "ELLIPSIS_PLACEHOLDER", "HIP source contains '...' placeholder."),
    (re.compile(r"\bTODO\b|\bFIXME\b"), "TODO_PLACEHOLDER", "HIP source contains unfinished TODO/FIXME marker."),
    (re.compile(r"^\s*pass\s*$", re.MULTILINE), "PYTHON_PASS_IN_HIP", "HIP source contains Python 'pass' statement."),
)

_CUDA_HALLUCINATIONS = (
    (re.compile(r"\bnvcuda\s*::\s*wmma\b|\bwmma\s*::"), "CUDA_WMMA_FORBIDDEN",
     "CUDA wmma API is unsupported on BW1000 gfx936; use __builtin_amdgcn_mmac_f32_16x16x16f16."),
    (re.compile(r"\bmma\.sync\b|\bcp\.async\b"), "CUDA_PTX_FORBIDDEN",
     "CUDA PTX mma.sync/cp.async is unsupported on BW1000 gfx936."),
    (re.compile(r"\b__shfl_(?:down|xor|up)?_sync\b"), "CUDA_SHFL_SYNC_FORBIDDEN",
     "CUDA __shfl_*_sync(mask, ...) is unsupported on HIP; use __shfl_xor(val, offset, 64) / __shfl_down(val, offset, 64)."),
    (re.compile(r"\b__activemask\s*\("), "CUDA_ACTIVEMASK_FORBIDDEN",
     "CUDA __activemask() is 32-bit; BW1000 gfx936 uses 64-bit wavefront masks (uint64_t)."),
    (re.compile(r"#\s*include\s*[<\"](?:cuda_runtime|cuda_fp16)\.h[>\"]"), "CUDA_HEADER_FORBIDDEN",
     "Use <hip/hip_runtime.h> and <hip/hip_fp16.h> instead of CUDA headers."),
    (re.compile(r"\b0xffffffff\b(?!ffffffff)", re.IGNORECASE), "CUDA_32BIT_MASK_SUSPECT",
     "32-bit 0xffffffff mask truncates Wave64 lanes on BW1000 gfx936; use 64-bit masks or maskless HIP __shfl_xor(..., 64)."),
)

_CDNA_HALLUCINATIONS = (
    (re.compile(r"\b__builtin_amdgcn_mfma_[A-Za-z0-9_]+\b|\bv_mfma_[A-Za-z0-9_]+\b"), "CDNA_MFMA_UNSUPPORTED_ON_GFX936",
     "AMD MI200/MI300 MFMA intrinsics are unsupported on BW1000 gfx936; use hlk_mmac_f32_16x16x16_f16(...) (3-arg __builtin_amdgcn_mmac_f32_16x16x16f16) with VGPR accumulators (AGPR=0)."),
    (re.compile(r"\baccvgpr\b|\bagpr\b", re.IGNORECASE), "CDNA_AGPR_UNSUPPORTED_ON_GFX936",
     "BW1000 gfx936 has AGPR=0; FP32 matrix accumulators live in VGPRs directly."),
)

_PREDEFINED_HLK_HELPERS = (
    "hlk_f32_to_f16_rn",
    "hlk_f16_to_f32",
    "hlk_wave64_sum_f32",
    "hlk_wave64_max_f32",
    "hlk_block_sum_f32",
    "hlk_block_max_f32",
    "hlk_mmac_f32_16x16x16_f16",
    "hlk_mmac_c_row",
    "hlk_mmac_c_col",
    "hlk_dual_round_bias_silu_f16",
    "hlk_mmac_f32_16x16x8_f32",
    "hlk_is_aligned16",
    "hlk_kahan_add_f32",
    "hlk_wave64_sum_f64",
    "hlk_block_sum_f64",
)
_HELPER_REDEF_RE = re.compile(
    r"__device__[^{;]*\b(" + "|".join(_PREDEFINED_HLK_HELPERS) + r")\s*\("
)


@dataclass
class HIPPreflightReport:
    passed: bool
    errors: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    resolved_launches: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "resolved_launches": dict(self.resolved_launches),
        }


def _strip_comments(source: str) -> str:
    no_block = re.sub(r"/\*[\s\S]*?\*/", " ", source)
    return re.sub(r"//[^\n]*", " ", no_block)


def _balanced_braces(code: str) -> bool:
    depth = 0
    for ch in code:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _extract_kernel_signature(code: str, symbol: str) -> tuple[str | None, str]:
    pattern = re.compile(
        rf'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?{re.escape(symbol)}\s*\(([^)]*)\)\s*\{{',
        re.MULTILINE,
    )
    match = pattern.search(code)
    if not match:
        alt = re.compile(
            rf'__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?{re.escape(symbol)}\s*\(([^)]*)\)\s*\{{',
            re.MULTILINE,
        ).search(code)
        if alt:
            return None, "MISSING_EXTERN_C"
        return None, "MISSING_KERNEL_SYMBOL"
    return match.group(1), "OK"


def _parse_pointer_param(param: str) -> dict[str, Any]:
    cleaned = " ".join(param.strip().split())
    is_ptr = "*" in cleaned
    is_const = bool(re.search(r"\bconst\b", cleaned))
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned)
    name = tokens[-1] if tokens else ""
    return {"raw": cleaned, "is_ptr": is_ptr, "is_const": is_const, "name": name}


def _check_wave32_half_reduction(code: str) -> bool:
    """Detect shuffle reductions that only cover 32 lanes (missing offset 32 on Wave64)."""
    has_shfl = bool(re.search(r"\b__shfl_(?:down|xor)\s*\(", code))
    if not has_shfl:
        return False
    has_32 = bool(
        re.search(r"\b__shfl_(?:down|xor)\s*\([^,]+,\s*(?:32|warpSize\s*/\s*2|64\s*/\s*2)\b", code)
        or re.search(r"for\s*\([^;]*=\s*(?:32|warpSize\s*/\s*2)\s*;", code)
        or "hlk_wave64_" in code
        or "hlk_block_sum_" in code
        or "hlk_block_max_" in code
    )
    has_16_start = bool(
        re.search(r"for\s*\([^;]*=\s*16\s*;", code)
        or re.search(r"\b__shfl_(?:down|xor)\s*\([^,]+,\s*16\b", code)
    )
    return has_16_start and not has_32


def _synthetic_unseen_probe(task_key: str, base_regime_id: str, axes: Sequence[str], sample_dims: Sequence[int]) -> list[int]:
    """Construct an unseen shape in the same regime to verify parametric launch generalization."""
    dims = [int(d) for d in sample_dims]
    if len(axes) == 1:
        n = dims[0]
        return [n + 1024] if n % 8 == 0 else [n + 1024]
    if len(axes) == 2:
        m, n = dims
        if base_regime_id == "irregular_row_tail":
            return [m + 64, n + 16]
        if base_regime_id == "tall_narrow":
            return [m + 256, n]
        if base_regime_id == "wide_aligned":
            return [m + 128, n]
        return [m + 64, n]
    if len(axes) == 3:
        m, n, k = dims
        if base_regime_id == "irregular_tail":
            return [m + 32, n + 32, k + 32]
        if base_regime_id == "wide_long_k":
            return [m, n + 512, k + 256]
        if base_regime_id == "tall_long_k":
            return [m + 512, n, k + 256]
        if base_regime_id == "medium_cu_fill":
            return [m, n, k + 128]
        return [m, n, k + 256]
    return dims


def preflight_hip_variant(
    abi: ABIContract,
    variant: HIPRegimeVariant,
    regime_shapes: Sequence[Mapping[str, Any]],
    *,
    extra_probe_dims: Sequence[Sequence[int]] = (),
    custom_splits: Sequence[Mapping[str, Any]] = (),
) -> HIPPreflightReport:
    """Run Gate 0 static verification on a candidate HIPRegimeVariant."""
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    resolved: dict[str, dict[str, Any]] = {}

    raw_src = variant.hip_source or ""
    if not raw_src.strip():
        errors.append({"code": "EMPTY_SOURCE", "message": "HIP source is empty."})
        return HIPPreflightReport(passed=False, errors=errors)

    code = _strip_comments(raw_src)
    if not _balanced_braces(code):
        errors.append({"code": "UNBALANCED_BRACES", "message": "HIP source has unbalanced '{' / '}' braces."})

    for pat, err_code, msg in _PLACEHOLDER_PATTERNS:
        if pat.search(code):
            errors.append({"code": err_code, "message": msg})

    for pat, err_code, msg in _CUDA_HALLUCINATIONS:
        if pat.search(code):
            errors.append({"code": err_code, "message": msg})

    for pat, err_code, msg in _CDNA_HALLUCINATIONS:
        if pat.search(code):
            errors.append({"code": err_code, "message": msg})

    redef_match = _HELPER_REDEF_RE.search(code)
    if redef_match:
        errors.append({
            "code": "PREDEFINED_HELPER_REDEFINED",
            "message": (
                f"Do NOT redefine predefined preamble helper {redef_match.group(1)!r}; "
                "it is already defined in the auto-prepended HLK_HIP_SHAPE_ABI_H preamble—call it directly."
            ),
        })

    if _check_wave32_half_reduction(code):
        errors.append({
            "code": "WAVE32_HALF_REDUCTION_ON_WAVE64",
            "message": (
                "Detected shuffle reduction starting at offset 16 without offset 32. "
                "BW1000 gfx936 has Wave64 (64 lanes); reductions MUST include offset 32."
            ),
        })

    # 1. ABI signature & pointer-only enforcement
    param_str, status = _extract_kernel_signature(code, variant.launch_spec.symbol)
    if status == "MISSING_EXTERN_C":
        errors.append({
            "code": "MISSING_EXTERN_C",
            "message": f'Kernel {variant.launch_spec.symbol!r} must be declared extern "C" __global__ void to prevent C++ name mangling.',
        })
    elif status == "MISSING_KERNEL_SYMBOL":
        errors.append({
            "code": "MISSING_KERNEL_SYMBOL",
            "message": f'Expected extern "C" __global__ void {variant.launch_spec.symbol}(...) entry point not found.',
        })
    else:
        raw_params = [p for p in (param_str or "").split(",") if p.strip()]
        expected_count = len(abi.args) + len(variant.launch_spec.workspace)
        if len(raw_params) != expected_count:
            errors.append({
                "code": "ABI_ARITY_MISMATCH",
                "message": (
                    f"Kernel expects {len(raw_params)} parameters, but frozen ABI + workspace requires "
                    f"exactly {expected_count} pointer-only tensor parameters (do not pass scalar int dims; use HIP_DIM_* macros)."
                ),
            })
        else:
            parsed = [_parse_pointer_param(p) for p in raw_params]
            for idx, pinfo in enumerate(parsed):
                if not pinfo["is_ptr"]:
                    errors.append({
                        "code": "NON_POINTER_KERNEL_PARAM",
                        "message": (
                            f"Parameter #{idx} ({pinfo['raw']!r}) is not a device pointer. "
                            "LaunchGraph/_hip_launch packs tensor data_ptr() only; read shape dimensions via HIP_DIM_* macros."
                        ),
                    })
                if idx < len(abi.args) and abi.args[idx].is_const:
                    if not pinfo["is_const"]:
                        errors.append({
                            "code": "INPUT_MISSING_CONST",
                            "message": f"Read-only input parameter #{idx} ({pinfo['name']}) must be const-qualified.",
                        })
                    pname = pinfo["name"]
                    if pname and re.search(rf"\b{re.escape(pname)}\s*\[[^\]]+\]\s*(?:[+\-*/%&|^]?=(?!=))", code):
                        errors.append({
                            "code": "CONST_INPUT_MUTATION",
                            "message": f"Read-only input buffer {pname!r} appears to be written in kernel body.",
                        })

    # 2. Multi-shape macro-parametric check & single-shape hardcoding guard
    expected_macros = [f"HIP_DIM_{ax}" for ax in abi.axes] + [f"HIP_DIM_{i}" for i in range(len(abi.axes))] + ["HIP_NUMEL"]
    if not any(m in code for m in expected_macros):
        errors.append({
            "code": "MISSING_SHAPE_MACROS",
            "message": (
                f"Multi-shape regime HIP kernel must reference shape macros ({', '.join(expected_macros[:len(abi.axes)+1])}) "
                "instead of hardcoding single-shape constants."
            ),
        })

    if len(regime_shapes) >= 2:
        # Detect dimension literals that appear exclusively in one shape of the regime
        dim_sets = [set(int(v) for v in row["values"]) for row in regime_shapes]
        common_dims = set.intersection(*dim_sets)
        all_dims = set.union(*dim_sets)
        shape_exclusive_large = {d for d in (all_dims - common_dims) if d > 256}
        for literal in sorted(shape_exclusive_large):
            if re.search(rf"(?<![A-Za-z0-9_]){literal}(?![A-Za-z0-9_])", code):
                errors.append({
                    "code": "SINGLE_SHAPE_HARDCODED_DIMENSION",
                    "message": (
                        f"Kernel hardcodes dimension literal {literal} which only belongs to a subset of shapes "
                        f"in regime {variant.regime_id!r}; use HIP_DIM_* macros for multi-shape generalization."
                    ),
                })

    # 3. Validate symbolic HIPLaunchSpec across all regime shapes + synthetic unseen probes
    probe_list: list[tuple[str, list[int]]] = []
    for row in regime_shapes:
        probe_list.append((str(row.get("shape_id", "x".join(map(str, row["values"])))), [int(v) for v in row["values"]]))
    if regime_shapes:
        sample = [int(v) for v in regime_shapes[0]["values"]]
        base_id = str(regime_shapes[0].get("base_regime_id", variant.regime_id))
        probe_list.append(("unseen_probe", _synthetic_unseen_probe(abi.task_key, base_id, abi.axes, sample)))
    for i, dims in enumerate(extra_probe_dims):
        probe_list.append((f"extra_probe_{i}", [int(v) for v in dims]))

    for label, dims in probe_list:
        try:
            launch = variant.launch_spec.resolve_for_dims(abi.axes, dims, len(abi.args))
        except ValueError as exc:
            errors.append({"code": "INVALID_LAUNCH_SPEC", "message": f"Shape {label} ({dims}): {exc}"})
            continue
        threads = math.prod(launch["block"])
        numel = math.prod(dims)
        if numel >= 64 and threads % 64 != 0:
            errors.append({
                "code": "NON_WAVE64_BLOCK_SIZE",
                "message": f"Shape {label} ({dims}): block threads {threads} is not a multiple of BW1000 Wave64 (64).",
            })
        if label != "unseen_probe" and not label.startswith("extra_probe_"):
            route = classify_operator_shape(abi.task_key, dims, custom_splits=custom_splits)
            if variant.regime_id != "__default__" and route["regime_id"] != variant.regime_id:
                warnings.append(
                    f"Shape {label} ({dims}) routes to {route['regime_id']!r} rather than {variant.regime_id!r}."
                )
        resolved[label] = launch

    return HIPPreflightReport(
        passed=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        resolved_launches=resolved,
    )
