"""HIP-Forge v7 Gate 0 preflight wrapper fixing launch-bounds/block-thread false positives.

Delegates all checks to `optimization.hip_verifier.preflight_hip_variant` without modifying
that shared file, and surgically filters `SINGLE_SHAPE_HARDCODED_DIMENSION` false positives
when the offending literal ONLY appears inside comments, `__launch_bounds__(...)`, or
explicit block/wavefront thread-count `constexpr` declarations.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from optimization.hip_gfx936_library import _strip_cpp_comments_and_strings
from optimization.hip_multishape import ABIContract, HIPRegimeVariant
from optimization.hip_verifier import HIPPreflightReport, preflight_hip_variant

_HARDCODE_MSG_RE = re.compile(r"hardcodes dimension literal\s+(\d+)\b")
_LAUNCH_BOUNDS_RE = re.compile(r"__launch_bounds__\s*\([^)]*\)")
_BLOCK_CONST_RE = re.compile(
    r"\bconstexpr\s+int\s+(?:TPR|BT|BLOCK_THREADS|THREADS|NUM_WAVES)\s*=\s*\d+\s*;"
)
_SHARED_CAPACITY_RE = re.compile(
    r"\b__shared__\s+(?:[A-Za-z_][A-Za-z_0-9]*\s+)+[A-Za-z_][A-Za-z_0-9]*\s*\[\s*(?:64|128|256|512|1024)\s*\]\s*;"
)


def check_static_bounds_hazards(source: str) -> dict[str, list[dict[str, str]]]:
    """Lightweight, conservative pointer-bound checks for generated HIP.

    The checker intentionally reports only unmistakable hazards.  It does not
    attempt to prove arbitrary C++ control flow and therefore avoids rejecting
    existing v8 PASS kernels.  Callers may surface the result as Gate-0
    warnings or errors according to their policy.
    """
    text = _strip_cpp_comments_and_strings(source)
    warnings: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    # A vector pointer indexed in a source with no visible element bound is a
    # review warning.  Common full_mn/n_vec guards are accepted globally.
    for match in re.finditer(r"\b(?:const\s+)?uint4\s*\*\s*(\w+)", text):
        name = match.group(1)
        if not re.search(rf"\b{re.escape(name)}\s*\[", text):
            continue
        if not re.search(r"\b(?:n_vec|idx|col|row|full_mn)\b", text):
            warnings.append({"code": "VECTOR_POINTER_BOUND_REVIEW", "message": f"uint4 pointer {name} is indexed without an obvious n_vec/index guard"})
    # Reinterpreting a row pointer as uint4 without either the project alignment
    # helper or an explicit aligned-N condition is a concrete tail hazard.
    for match in re.finditer(r"reinterpret_cast\s*<\s*uint4\s*\*>\s*\(\s*(row_ptr|row)\b", text):
        if "hlk_is_aligned16" not in text and not re.search(r"HIP_DIM_N\s*%\s*8\s*==\s*0", text):
            errors.append({"code": "UNGUARDED_UINT4_ROW_CAST", "message": "reinterpret_cast<uint4*> on row pointer lacks hlk_is_aligned16 or aligned-N guard"})
    return {"warnings": warnings, "errors": errors}


def _strip_launch_and_thread_constants(source: str) -> str:
    """Mask comments/strings via shared C++ lexer, `__launch_bounds__(...)`, block-thread `constexpr`, and `__shared__` max-block arrays."""
    stripped = _strip_cpp_comments_and_strings(source)
    no_lb = _LAUNCH_BOUNDS_RE.sub(" ", stripped)
    no_bc = _BLOCK_CONST_RE.sub(" ", no_lb)
    return _SHARED_CAPACITY_RE.sub(" ", no_bc)


def preflight_hip_variant_v7(
    abi: ABIContract,
    variant: HIPRegimeVariant,
    regime_shapes: Sequence[Mapping[str, Any]],
    *,
    extra_probe_dims: Sequence[Sequence[int]] = (),
    custom_splits: Sequence[Mapping[str, Any]] = (),
) -> HIPPreflightReport:
    """Run Gate 0 preflight with surgical exemption for launch/block-thread constants."""
    rep = preflight_hip_variant(
        abi,
        variant,
        regime_shapes,
        extra_probe_dims=extra_probe_dims,
        custom_splits=custom_splits,
    )
    hazards = check_static_bounds_hazards(variant.hip_source)
    if hazards["errors"] or hazards["warnings"]:
        rep = HIPPreflightReport(
            passed=rep.passed and not hazards["errors"],
            errors=[*rep.errors, *hazards["errors"]],
            warnings=[*rep.warnings, *hazards["warnings"]],
            resolved_launches=dict(rep.resolved_launches),
        )
    if rep.passed or not rep.errors:
        return rep

    masked_code = _strip_launch_and_thread_constants(variant.hip_source)
    kept_errors: list[dict[str, str]] = []
    for err in rep.errors:
        if err.get("code") == "SINGLE_SHAPE_HARDCODED_DIMENSION":
            m = _HARDCODE_MSG_RE.search(str(err.get("message") or ""))
            if m:
                lit = m.group(1)
                if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(lit)}(?![A-Za-z0-9_])", masked_code):
                    continue
        kept_errors.append(err)

    return HIPPreflightReport(
        passed=not kept_errors,
        errors=kept_errors,
        warnings=list(rep.warnings),
        resolved_launches=dict(rep.resolved_launches),
    )
