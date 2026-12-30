"""P3 unified structured error/resource feedback and repeated-error escalation helpers."""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

_RESOURCE_KEYS = (
    "vgpr_count",
    "sgpr_count",
    "lds_bytes",
    "static_lds_bytes",
    "vgpr_spill_count",
    "scratch_spill_bytes",
)


def extract_error_signature(failed_stage: str, diagnostic: str) -> dict[str, Any]:
    """Extract a shape-label-free, model-agnostic failure signature for repeat detection."""
    stage = str(failed_stage or "unknown").strip()
    text = str(diagnostic or "")
    bad_match = re.search(r"bad=(\d+)", text)
    err_match = re.search(r"max_err=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", text)
    code_match = re.findall(r'"code":\s*"([A-Z_0-9]+)"', text)
    # Use failure class + error order of magnitude (without leaking shape labels).
    bad_count = int(bad_match.group(1)) if bad_match else None
    err_order: int | None = None
    if err_match:
        val = float(err_match.group(1))
        if math.isfinite(val) and val > 0:
            err_order = int(math.floor(math.log10(val)))
    if stage == "gate2_correctness":
        if "nonfinite" in text.lower():
            err_kind = "nonfinite_output"
        elif bad_count is not None:
            err_kind = f"tol_exceeded:bad={bad_count}:mag=1e{err_order}" if err_order is not None else f"tol_exceeded:bad={bad_count}"
        else:
            err_kind = "numeric_mismatch"
    elif stage in ("gate0_preflight", "gate0_materialize"):
        err_kind = code_match[0] if code_match else re.sub(r"\s+", " ", text)[:60].strip().lower()
    elif stage == "gate1_compile":
        if "redefinition" in text.lower():
            err_kind = "symbol_or_typedef_redefinition"
        elif "undeclared" in text.lower() or "no matching" in text.lower():
            err_kind = "undeclared_or_signature_mismatch"
        else:
            err_kind = "compile_error"
    else:
        err_kind = stage
    return {
        "stage": stage,
        "kind": err_kind,
        "bad_count": bad_count,
        "error_order_log10": err_order,
    }


def signature_key(sig: Mapping[str, Any]) -> tuple[str, str]:
    return (str(sig.get("stage") or ""), str(sig.get("kind") or ""))


def build_repeated_error_escalation(
    prior_signatures: Sequence[Mapping[str, Any]],
    current_signature: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Escalate debugging direction when the same failure signature repeats >= 2 times."""
    cur_key = signature_key(current_signature)
    repeats = sum(1 for sig in prior_signatures if signature_key(sig) == cur_key)
    if repeats < 2:
        return None
    stage = str(current_signature.get("stage") or "")
    if stage == "gate2_correctness":
        guidance = (
            "The same numerical error signature has repeated without improvement. "
            "Do not repeat a similar thread-local edit; escalate to the next computation stage: "
            "inspect Wave64 intra-wave reduction order, cross-wave merging precision, residual/error "
            "propagation (e.g., compensated tree or higher-precision block helper), boundary clamping, "
            "or intermediate rounding order. Never use disallowed launch expressions such as sizeof."
        )
        direction = "escalate_reduction_or_rounding_stage"
    elif stage in ("gate0_preflight", "gate0_materialize"):
        guidance = (
            "The same preflight or parameter validation error repeated. Re-check required writable "
            "parameters, cross-parameter constraints, and legal launch expressions; change the violated "
            "constraint directly instead of retrying the same configuration."
        )
        direction = "fix_violated_contract_constraint"
    elif stage == "gate1_compile":
        guidance = (
            "The same compile error repeated. Remove conflicting redefinitions, verify pre-included "
            "helper signatures and argument types, and emit a minimal valid fix."
        )
        direction = "fix_compile_interface_mismatch"
    else:
        guidance = "The same failure repeated; choose a structurally different repair hypothesis."
        direction = "switch_repair_direction"
    return {
        "repeat_count": repeats,
        "signature": dict(current_signature),
        "recommended_direction": direction,
        "guidance": guidance,
    }


def build_structured_resource_feedback(
    isa: Mapping[str, Any] | None,
    pmc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize observed compiler/PMC resources while marking missing counters explicitly."""
    isa_map = isa if isinstance(isa, Mapping) else {}
    resources: dict[str, Any] = {}
    missing: list[str] = []
    for key in _RESOURCE_KEYS:
        val = isa_map.get(key)
        resources[key] = val
        if val is None:
            missing.append(key)
    observed_pmc = pmc if isinstance(pmc, Mapping) and pmc else None
    if observed_pmc is None:
        missing.append("pmc_counters")
    return {
        "resources": resources,
        "observed_pmc": dict(observed_pmc) if observed_pmc is not None else None,
        "logical_traffic_note": "Derived roofline/byte estimates are logical traffic, not measured HBM counters.",
        "missing_fields": missing,
    }
