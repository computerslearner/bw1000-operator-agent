"""Safety and scope checks for feedback-Agent HIP edits on BW1000."""
from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from optimization.hip_candidates import TRANSFORM_FAMILIES

_KERNEL_SIGNATURE = re.compile(
    r'(?:extern\s+"C"\s+)?__global__\s+void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)', re.MULTILINE
)
_FORBIDDEN = (
    (re.compile(r"\b(?:hipMalloc|hipFree|hipMemcpy|hipLaunchKernel|cudaMalloc|cudaMemcpy)\b"), "HOST_RUNTIME_EDIT"),
    (re.compile(r"#\s*include\s*[<\"](?:cuda_runtime|cuda_fp16)\.h[>\"]"), "CUDA_HEADER"),
    (re.compile(r"\b(?:mma\.sync|cp\.async|nvcuda::wmma|wmma::)\b"), "CUDA_DIALECT"),
    (re.compile(r"\b(?:TODO|FIXME)\b|\.\.\."), "INCOMPLETE_SOURCE"),
    (re.compile(r"\b(?:system|popen|fork|execve|dlopen)\s*\("), "PROCESS_OR_DLOPEN"),
)


@dataclass(frozen=True)
class TransformValidation:
    passed: bool
    family: str
    changed_lines: int
    errors: tuple[dict[str, str], ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "family": self.family, "changed_lines": self.changed_lines,
                "errors": list(self.errors), "warnings": list(self.warnings)}


def source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _locked_blocks(source: str) -> list[str]:
    pattern = re.compile(r"HIP_AGENT_LOCKED_BEGIN\s*(.*?)HIP_AGENT_LOCKED_END", re.DOTALL)
    return [match.group(1) for match in pattern.finditer(source)]


def _changed_lines(parent: str, candidate: str) -> tuple[int, list[str]]:
    diff = list(difflib.unified_diff(parent.splitlines(), candidate.splitlines(), lineterm=""))
    changed = [line for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    return len(changed), changed


def _family_signal(family: str, parent: str, candidate: str, provenance: Mapping[str, Any]) -> bool:
    changed = candidate != parent
    if not changed:
        return False
    if family == "algorithm_structure":
        # A dataflow or reduction edit must be visible in source or its recorded
        # launch graph, rather than being an Agent-only explanation.
        tokens = ("reduce", "accum", "mmac", "silu", "bias", "for (", "for(", "if (")
        return any(token in candidate and token not in parent for token in tokens) or bool(provenance.get("algorithm_graph_changed"))
    if family == "parallel_mapping":
        tokens = ("threadIdx", "blockIdx", "warp", "wave", "__launch_bounds__", "grid")
        return any(token in candidate and token not in parent for token in tokens) or bool(provenance.get("launch_changed"))
    # HCU generated code commonly expresses vectorized memory changes through
    # the tilelang buffer helper rather than CUDA-style vector types.  Match
    # the concrete helper width and loop stride so a real HIP memory edit is
    # not rejected merely because the generic word ``load`` already existed
    # in the parent source.
    tokens = (
        "__shared__", "lds", "prefetch", "float4", "half4", "half2",
        "hcu_buffer_load<half_t, 4", "hcu_buffer_load<half_t, 8",
        "hcu_buffer_store<half_t, 4", "hcu_buffer_store<half_t, 8",
        "make_float2(A_scalar", "A_scalar = (float)",
    )
    return any(token in candidate and token not in parent for token in tokens) or bool(provenance.get("memory_path_changed"))


def validate_hip_patch(parent_source: str, candidate_source: str, *, transform_family: str,
                       provenance: Mapping[str, Any] | None = None,
                       min_changed_lines: int = 2) -> TransformValidation:
    """Validate one Agent edit before compilation.

    Host ABI and every explicitly locked source block must remain byte-identical.
    The edit must also expose a mechanism signal for its registered family.
    """
    provenance = provenance or {}
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    if transform_family not in TRANSFORM_FAMILIES:
        errors.append({"code": "UNKNOWN_TRANSFORM_FAMILY", "message": transform_family})
        return TransformValidation(False, transform_family, 0, tuple(errors))
    if not isinstance(parent_source, str) or not isinstance(candidate_source, str):
        errors.append({"code": "SOURCE_NOT_TEXT", "message": "HIP parent and candidate must be text"})
        return TransformValidation(False, transform_family, 0, tuple(errors))
    changed_count, _ = _changed_lines(parent_source, candidate_source)
    if changed_count < min_changed_lines:
        errors.append({"code": "CHANGE_TOO_SMALL", "message": f"only {changed_count} changed lines"})
    parent_sig = _KERNEL_SIGNATURE.search(parent_source)
    candidate_sig = _KERNEL_SIGNATURE.search(candidate_source)
    if not parent_sig or not candidate_sig:
        errors.append({"code": "KERNEL_SIGNATURE_MISSING", "message": "both sources need a global HIP kernel"})
    elif parent_sig.group(0) != candidate_sig.group(0):
        errors.append({"code": "ABI_SIGNATURE_CHANGED", "message": "kernel symbol or pointer signature changed"})
    if _locked_blocks(parent_source) != _locked_blocks(candidate_source):
        errors.append({"code": "LOCKED_REGION_CHANGED", "message": "HIP_AGENT_LOCKED_BEGIN/END region changed"})
    for pattern, code in _FORBIDDEN:
        if pattern.search(candidate_source):
            errors.append({"code": code, "message": "forbidden host, CUDA or unfinished construct in HIP source"})
    if not _family_signal(transform_family, parent_source, candidate_source, provenance):
        errors.append({"code": "NO_REGISTERED_MECHANISM", "message": f"edit does not show a {transform_family} mechanism"})
    if "__shfl_" in candidate_source and "64" not in candidate_source:
        warnings.append("shuffle edit has no explicit Wave64 width in source")
    return TransformValidation(not errors, transform_family, changed_count, tuple(errors), tuple(warnings))


def diff_scope(diff: bytes) -> set[str]:
    """Return paths mentioned by a textual patch for pre-application checks."""
    try:
        text = diff.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("HIP patch must be UTF-8 text") from exc
    paths: set[str] = set()
    for line in text.splitlines():
        if line.startswith("+++ b/"):
            paths.add(line[6:])
        elif line.startswith("--- a/"):
            paths.add(line[6:])
    if not paths:
        raise ValueError("HIP patch has no file paths")
    return paths


def validate_patch_scope(diff: bytes, *, source_name: str = "kernel.hip") -> None:
    paths = diff_scope(diff)
    if paths != {source_name}:
        raise ValueError(f"HIP patch may only edit {source_name}, got {sorted(paths)}")

