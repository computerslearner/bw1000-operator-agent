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


def _strip_launch_and_thread_constants(source: str) -> str:
    """Mask comments/strings via shared C++ lexer, `__launch_bounds__(...)`, and block-thread `constexpr int`."""
    stripped = _strip_cpp_comments_and_strings(source)
    no_lb = _LAUNCH_BOUNDS_RE.sub(" ", stripped)
    return _BLOCK_CONST_RE.sub(" ", no_lb)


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
