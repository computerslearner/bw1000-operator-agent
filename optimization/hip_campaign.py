"""Single feedback-driven HIP optimization campaign.

This module stops at a reproducible candidate decision.  It does not claim a
performance win until correctness, structural and same-card timing gates have
all passed.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from optimization.hip_candidates import HIPCandidateStore, HIPSourceCandidate, TRANSFORM_FAMILIES
from optimization.hip_profile import validate_profile
from optimization.hip_transforms import TransformValidation, validate_hip_patch, validate_patch_scope


RESPONSE_FIELDS = {
    "action", "mechanism_family", "evidence_ids", "hypothesis", "expected_observation",
    "falsification", "patch", "affected_shapes", "unchanged_shapes", "risk_shapes", "fallback",
}


def build_feedback_context(*, parent: HIPSourceCandidate, task_contract: Mapping[str, Any],
                           profile: Mapping[str, Any], hardware_snapshot: Mapping[str, Any],
                           history: Sequence[Mapping[str, Any]] = (),
                           allowed_families: Sequence[str] = tuple(TRANSFORM_FAMILIES)) -> dict[str, Any]:
    """Build the complete, bounded input supplied to the feedback Agent."""
    validate_profile(profile, candidate_id=parent.id, shape_id=profile["binding"]["shape_id"])
    families = [str(item) for item in allowed_families]
    if not families or any(item not in TRANSFORM_FAMILIES for item in families):
        raise ValueError("allowed_families contains an unknown HIP transform family")
    return {
        "schema_version": "hip-feedback-context-v1",
        "parent": {
            "candidate_id": parent.id,
            "parent_id": parent.manifest["parent_id"],
            "source_sha256": parent.source_sha256,
            "g0_tilelang_source_sha256": parent.manifest["g0_tilelang_source_sha256"],
            "g0_generated_hip_sha256": parent.manifest["g0_generated_hip_sha256"],
            "source": parent.source,
            "transform_family": parent.manifest["transform_family"],
            "shape_scope": parent.manifest.get("provenance", {}).get("shape_scope"),
        },
        "task_contract": dict(task_contract),
        "profile": dict(profile),
        "hardware_snapshot": dict(hardware_snapshot),
        "history": [dict(row) for row in history],
        "allowed_transform_families": families,
        "constraints": {
            "target": "AMD/Hygon BW1000 HCU, actual captured architecture only",
            "wavefront": "use recorded hardware wavefront size, never import CUDA warp32 assumptions",
            "correctness_before_timing": True,
            "host_abi_locked": True,
            "unknown_profile_fields_must_remain_unknown": True,
            "one_patch_per_attempt": True,
        },
    }


def parse_feedback_response(payload: str | bytes | Mapping[str, Any], *, allowed_families: Sequence[str]) -> dict[str, Any]:
    if isinstance(payload, (str, bytes)):
        try:
            response = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("feedback Agent response must be valid JSON") from exc
    else:
        response = dict(payload)
    if not isinstance(response, dict) or set(response) != RESPONSE_FIELDS:
        raise ValueError(f"feedback response fields must be exactly {sorted(RESPONSE_FIELDS)}")
    if response["action"] not in ("patch", "stop"):
        raise ValueError("feedback action must be patch or stop")
    if response["mechanism_family"] not in allowed_families:
        raise ValueError("feedback mechanism family is not allowed for this attempt")
    for key in ("hypothesis", "expected_observation", "falsification", "fallback"):
        if not isinstance(response[key], str) or not response[key].strip():
            raise ValueError(f"feedback field {key} must be non-empty text")
    for key in ("evidence_ids", "affected_shapes", "unchanged_shapes", "risk_shapes"):
        if not isinstance(response[key], list) or not all(isinstance(item, str) and item for item in response[key]):
            raise ValueError(f"feedback field {key} must be a list of text identifiers")
    if response["action"] == "patch":
        if not isinstance(response["patch"], str) or not response["patch"].strip():
            raise ValueError("patch action requires a unified text patch")
        validate_patch_scope(response["patch"].encode("utf-8"))
    elif response["patch"] not in (None, ""):
        raise ValueError("stop action must not carry a patch")
    return response


def _median(values: Sequence[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("timing samples must be positive")
    return float(statistics.median(values))


def _relative_iqr(values: Sequence[float]) -> float:
    if len(values) < 2:
        return float("inf")
    ordered = sorted(float(value) for value in values)
    q1 = statistics.quantiles(ordered, n=4, method="inclusive")[0]
    q3 = statistics.quantiles(ordered, n=4, method="inclusive")[2]
    return (q3 - q1) / _median(ordered)


@dataclass(frozen=True)
class TimingGate:
    passed: bool
    parent_median_us: float
    candidate_median_us: float
    speedup: float
    aa_drift: float
    candidate_relative_iqr: float
    useful_gain_threshold: float
    control_regressions: dict[str, float]
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "parent_median_us": self.parent_median_us,
                "candidate_median_us": self.candidate_median_us, "speedup": self.speedup,
                "aa_drift": self.aa_drift, "candidate_relative_iqr": self.candidate_relative_iqr,
                "useful_gain_threshold": self.useful_gain_threshold,
                "control_regressions": self.control_regressions, "errors": list(self.errors)}


def same_card_timing_gate(*, aa_reference_us: Sequence[float], aa_repeat_us: Sequence[float],
                          parent_us: Sequence[float], candidate_us: Sequence[float],
                          controls: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
                          correctness_passed: bool, structural_changed: bool,
                          max_relative_iqr: float = 0.10, min_gain: float = 0.03,
                          max_shape_regression: float = 0.03) -> TimingGate:
    errors: list[str] = []
    try:
        aa_ref = _median(aa_reference_us)
        aa_repeat = _median(aa_repeat_us)
        parent = _median(parent_us)
        candidate = _median(candidate_us)
    except ValueError as exc:
        return TimingGate(False, 0, 0, 0, float("inf"), float("inf"), min_gain, {}, (str(exc),))
    drift = abs(aa_repeat - aa_ref) / aa_ref
    iqr = _relative_iqr(candidate_us)
    speedup = parent / candidate - 1.0
    threshold = max(min_gain, 3.0 * drift)
    regressions: dict[str, float] = {}
    for shape_id, (control_parent, control_candidate) in (controls or {}).items():
        try:
            regression = _median(control_candidate) / _median(control_parent) - 1.0
        except ValueError:
            regression = float("inf")
        regressions[str(shape_id)] = regression
        if regression > max_shape_regression:
            errors.append(f"control shape {shape_id} regressed by {regression:.3%}")
    if not correctness_passed:
        errors.append("correctness gate failed")
    if not structural_changed:
        errors.append("device graph or registered mechanism did not change")
    if iqr > max_relative_iqr:
        errors.append(f"candidate relative IQR {iqr:.3%} exceeds {max_relative_iqr:.3%}")
    if speedup < threshold:
        errors.append(f"speedup {speedup:.3%} is below useful threshold {threshold:.3%}")
    return TimingGate(not errors, parent, candidate, speedup, drift, iqr, threshold, regressions, tuple(errors))


@dataclass(frozen=True)
class FeedbackAttempt:
    parent_id: str
    response: dict[str, Any]
    transform_validation: TransformValidation | None
    candidate_id: str | None
    timing_gate: TimingGate | None

    def to_dict(self) -> dict[str, Any]:
        return {"parent_id": self.parent_id, "response": self.response,
                "transform_validation": self.transform_validation.to_dict() if self.transform_validation else None,
                "candidate_id": self.candidate_id,
                "timing_gate": self.timing_gate.to_dict() if self.timing_gate else None}


class FeedbackCampaign:
    """One-candidate-at-a-time controller for the first HIP research phase."""

    def __init__(self, store: HIPCandidateStore, *, max_candidates: int = 1, max_repairs: int = 1):
        if max_candidates < 1 or max_repairs < 0:
            raise ValueError("invalid HIP feedback budget")
        self.store = store
        self.max_candidates = max_candidates
        self.max_repairs = max_repairs
        self.attempts: list[FeedbackAttempt] = []

    def apply_response(self, parent_id: str, response: Mapping[str, Any], *, allowed_families: Sequence[str],
                       provenance: Mapping[str, Any] | None = None,
                       shape_id: str | None = None) -> FeedbackAttempt:
        if sum(item.response.get("action") == "patch" and item.candidate_id is not None
               for item in self.attempts) >= self.max_candidates:
            raise ValueError("HIP feedback candidate budget exhausted")
        parsed = parse_feedback_response(response, allowed_families=allowed_families)
        if shape_id is not None:
            if parsed["action"] == "patch" and parsed["affected_shapes"] != [shape_id]:
                raise ValueError("feedback patch must affect exactly its bound shape")
            if parsed["action"] == "patch" and shape_id in parsed["unchanged_shapes"]:
                raise ValueError("feedback patch cannot mark its bound shape unchanged")
        parent = self.store.load(parent_id)
        if parsed["action"] == "stop":
            attempt = FeedbackAttempt(parent_id, parsed, None, None, None)
            self.attempts.append(attempt)
            return attempt
        candidate_source = parent.source
        patch = parsed["patch"].encode("utf-8")
        # CandidateStore applies only a textual patch.  The transform validator
        # then checks ABI, locked blocks and mechanism scope before publication.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel.hip").write_text(parent.source, encoding="utf-8", newline="\n")
            from optimization.candidates import apply_diff, read_tree
            apply_diff(root, patch)
            files = read_tree(root)
            candidate_source = files["kernel.hip"].decode("utf-8")
        validation = validate_hip_patch(parent.source, candidate_source,
                                        transform_family=parsed["mechanism_family"],
                                        provenance=provenance)
        if not validation.passed:
            rejected = sum(item.response.get("action") == "patch" and item.candidate_id is None
                           for item in self.attempts)
            if rejected >= self.max_repairs:
                raise ValueError("HIP feedback repair budget exhausted")
            attempt = FeedbackAttempt(parent_id, parsed, validation, None, None)
            self.attempts.append(attempt)
            return attempt
        candidate = self.store.apply_patch(parent_id, patch, transform_family=parsed["mechanism_family"],
                                           provenance=provenance, shape_id=shape_id)
        attempt = FeedbackAttempt(parent_id, parsed, validation, candidate.id, None)
        self.attempts.append(attempt)
        return attempt

    def attach_timing(self, attempt: FeedbackAttempt, gate: TimingGate) -> FeedbackAttempt:
        updated = FeedbackAttempt(attempt.parent_id, attempt.response, attempt.transform_validation,
                                  attempt.candidate_id, gate)
        self.attempts[self.attempts.index(attempt)] = updated
        return updated

