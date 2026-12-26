"""Shape-aware single-Agent feedback controller for generated HIP sources.

This controller is the bridge between the compact shape router and the existing
HIP feedback candidate gate.  It deliberately keeps one model context per
shape, one skill card per request, and one shape-scoped patch per attempt.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from agent.hip_single_agent import (
    ShapeBoardRow,
    build_routed_context,
    parse_diagnosis,
    parse_strategy,
    parse_decision,
)
from agent.hip_prompt_cards import render_system_prompt
from optimization.hip_campaign import FeedbackAttempt, FeedbackCampaign
from optimization.hip_candidates import HIPCandidateStore, TRANSFORM_FAMILIES
from optimization.hip_patch_normalizer import normalize_feedback_patch
from optimization.hip_profile import validate_profile
from optimization.hip_shape_regimes import ShapeDescriptor, describe_shape


# The feedback store has three source-transform families.  Shape dispatch is
# still represented by a shape-specific algorithm patch, so it is kept inside
# the algorithm family without inventing a fourth source-transform contract.
SKILL_TO_FAMILY = {
    "matrix_instruction_probe": "algorithm_structure",
    "parallel_mapping_probe": "parallel_mapping",
    "memory_pipeline_probe": "memory_pipeline",
    "reduce_sum_vectorization": "memory_pipeline",
    "reduce_sum_split_reduction": "algorithm_structure",
    "reduce_sum_tail_safe": "algorithm_structure",
}


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _shape_descriptor(shape: Mapping[str, Any]) -> ShapeDescriptor:
    required = {"shape_id", "values", "dtype", "layout", "stage"}
    missing = required - set(shape)
    if missing:
        raise ValueError(f"shape record lacks fields: {sorted(missing)}")
    return describe_shape(
        task_key=str(shape.get("task_key") or shape.get("task") or ""),
        shape_id=str(shape["shape_id"]),
        dims=[int(value) for value in shape["values"]],
        dtype=str(shape["dtype"]),
        layout=str(shape["layout"]),
        stage=str(shape["stage"]),
        source_scope="shape_specific",
    )


def _family_for_skill(skill_id: str) -> str:
    try:
        return SKILL_TO_FAMILY[skill_id]
    except KeyError as exc:
        raise ValueError(f"skill {skill_id!r} has no registered HIP transform family") from exc


def validate_shape_diagnosis(
    diagnosis: str | Mapping[str, Any],
    *,
    descriptor: ShapeDescriptor,
    route: Any,
) -> dict[str, Any]:
    """Tie model diagnosis to the controller's measured/geometric route."""
    value = parse_diagnosis(diagnosis)
    if value["target_shape"] != descriptor.shape_id:
        raise ValueError("diagnosis target_shape does not match the locked shape")
    if value["regime"] != descriptor.regime_id:
        raise ValueError("diagnosis regime does not match the shape descriptor")
    if value["selected_skill"] != route.selected_skill:
        raise ValueError("diagnosis selected_skill does not match the routed skill")
    if value["selected_axis"] != route.selected_axis:
        raise ValueError("diagnosis selected_axis does not match the routed axis")
    if not set(route.evidence_ids).issubset(set(value["evidence_ids"])):
        raise ValueError("diagnosis must cite every route evidence ID")
    unknown = set(route.metric_card.unknown_fields if route.metric_card else ())
    if not unknown.issubset(set(value["unknown_fields"])):
        raise ValueError("diagnosis must preserve unknown profile fields")
    return value


def validate_shape_strategy(
    strategy: str | Mapping[str, Any],
    *,
    descriptor: ShapeDescriptor,
    route: Any,
) -> dict[str, Any]:
    """Reject plans that broaden a shape-scoped candidate or change axes."""
    value = parse_strategy(strategy)
    if value["target_shapes"] != [descriptor.shape_id]:
        raise ValueError("strategy must target exactly the locked shape")
    if value["candidate_scope"] != "shape_specific":
        raise ValueError("HIP source candidates must remain shape_specific")
    if value["selected_axis"] != route.selected_axis:
        raise ValueError("strategy selected_axis does not match the routed axis")
    return value


@dataclass(frozen=True)
class ShapeAgentRequest:
    """A fully bound request sent to one mode of the single model service."""

    shape: ShapeDescriptor
    route: Any
    mode: str
    context: dict[str, Any]
    allowed_family: str
    context_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape.to_dict(),
            "route": self.route.to_dict(),
            "mode": self.mode,
            "allowed_family": self.allowed_family,
            "context_sha256": self.context_sha256,
        }


class ShapeAwareFeedbackController:
    """Build and gate one shape-scoped request without running hardware work."""

    def __init__(self, store: HIPCandidateStore, *, max_candidates: int = 1, max_repairs: int = 1):
        self.store = store
        self.campaign = FeedbackCampaign(store, max_candidates=max_candidates, max_repairs=max_repairs)

    def build_request(
        self,
        *,
        mode: str,
        parent_id: str,
        shape: Mapping[str, Any],
        profile: Mapping[str, Any],
        hardware_card: Mapping[str, Any],
        task_contract: Mapping[str, Any],
        shape_board: Sequence[Mapping[str, Any] | ShapeBoardRow] = (),
        history_summary: Sequence[Mapping[str, Any]] = (),
        failure: Mapping[str, Any] | None = None,
    ) -> ShapeAgentRequest:
        descriptor = _shape_descriptor({**dict(shape), "task_key": task_contract.get("task_key")})
        parent = self.store.load(parent_id, task_key=str(task_contract["task_key"]),
                                 task_hash=str(task_contract["task_hash"]))
        if parent.shape_id != descriptor.shape_id:
            raise ValueError(
                f"shape-scoped Agent parent mismatch: parent={parent.shape_id!r}, target={descriptor.shape_id!r}"
            )
        validate_profile(profile, candidate_id=parent.id, shape_id=descriptor.shape_id)
        context, route = build_routed_context(
            mode=mode,
            descriptor=descriptor,
            profile=profile,
            parent={
                "candidate_id": parent.id,
                "parent_id": parent.manifest["parent_id"],
                "source_sha256": parent.source_sha256,
                "source": parent.source,
                "shape_scope": parent.manifest.get("provenance", {}).get("shape_scope"),
            },
            hardware_card=hardware_card,
            task_contract=task_contract,
            shape_board=shape_board,
            history_summary=history_summary,
            failure=failure,
        )
        if route.selected_skill == "measurement_required":
            # A missing dynamic fact can still be sent to diagnosis/plan so the
            # model can request the measurement.  It may not emit a patch from
            # this context because no source-transform family is justified.
            family = "measurement_required"
        else:
            family = _family_for_skill(route.selected_skill)
            if family not in TRANSFORM_FAMILIES:
                raise ValueError(f"routed family is not a registered transform family: {family}")
        context["candidate_gate"] = {
            "parent_candidate_id": parent.id,
            "shape_id": descriptor.shape_id,
            "required_scope": "shape_specific",
            "allowed_transform_family": family if family in TRANSFORM_FAMILIES else None,
            "shape_source_sha256": parent.source_sha256,
            "must_run_correctness_before_timing": True,
        }
        context["context_integrity"] = {
            "parent_source_sha256": parent.source_sha256,
            "task_contract_sha256": _canonical_digest(task_contract),
            "profile_sha256": _canonical_digest(profile),
        }
        return ShapeAgentRequest(
            shape=descriptor,
            route=route,
            mode=mode,
            context=context,
            allowed_family=family,
            context_sha256=_canonical_digest(context),
        )

    def validate_diagnosis(self, request: ShapeAgentRequest, payload: str | Mapping[str, Any]) -> dict[str, Any]:
        return validate_shape_diagnosis(payload, descriptor=request.shape, route=request.route)

    def validate_strategy(self, request: ShapeAgentRequest, payload: str | Mapping[str, Any]) -> dict[str, Any]:
        return validate_shape_strategy(payload, descriptor=request.shape, route=request.route)

    def validate_decision(self, request: ShapeAgentRequest, payload: str | Mapping[str, Any]) -> dict[str, Any]:
        value = parse_decision(payload)
        if value["target_shape"] != request.shape.shape_id:
            raise ValueError("decision target_shape does not match the locked shape")
        if not set(request.route.evidence_ids).issubset(set(value["evidence_ids"])):
            raise ValueError("decision must cite every route evidence ID")
        return value

    def default_system_prompt(self, request: ShapeAgentRequest, schema: Mapping[str, Any] | None = None) -> str:
        return render_system_prompt(
            mode=request.mode,
            skill_id=request.context["skill_card"]["skill_id"],
            hardware_card=request.context["hardware_card"],
            output_schema=schema,
            shape=request.context["shape"],
            route=request.context["route"],
        )

    def validate_mode_response(self, request: ShapeAgentRequest, payload: str | Mapping[str, Any]) -> dict[str, Any]:
        if request.mode == "diagnosis":
            return self.validate_diagnosis(request, payload)
        if request.mode == "plan":
            return self.validate_strategy(request, payload)
        if request.mode == "decision":
            return self.validate_decision(request, payload)
        # code and repair use the existing feedback response contract.  This
        # validation does not publish a candidate.  Publication remains an
        # explicit apply_feedback_response call after compile/correctness gates.
        from optimization.hip_campaign import parse_feedback_response
        value = parse_feedback_response(payload, allowed_families=[request.allowed_family])
        if value["action"] == "patch" and value["affected_shapes"] != [request.shape.shape_id]:
            raise ValueError("code response must affect exactly the locked shape")
        return value

    def invoke_model(
        self,
        request: ShapeAgentRequest,
        *,
        model_config: Mapping[str, Any],
        system_prompt: str,
        schema: Mapping[str, Any] | None,
        timeout_seconds: float = 180.0,
        backend: Any | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Send the already-bound context through the repository model transport.

        This method performs no candidate publication.  The returned JSON must
        still pass ``validate_diagnosis``/``validate_strategy`` or
        ``apply_feedback_response`` before it can affect the portfolio.
        """
        if system_prompt is None:
            system_prompt = self.default_system_prompt(request, schema)
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("single-Agent system prompt is required")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if backend is None:
            from agent.model_backends import dispatch_before_deadline, get_backend
            backend = get_backend(model_config)
        else:
            from agent.model_backends import dispatch_before_deadline
        body = backend.request(model_config, system_prompt, request.context, schema)
        raw = dispatch_before_deadline(backend, model_config, body, timeout_seconds)
        reply = backend.decode(model_config, raw)
        try:
            value = json.loads(reply.text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("single-Agent model reply must be a JSON object") from exc
        if not isinstance(value, dict):
            raise ValueError("single-Agent model reply must decode to an object")
        return value, dict(reply.usage)

    def apply_feedback_response(
        self,
        request: ShapeAgentRequest,
        *,
        parent_id: str,
        response: Mapping[str, Any],
    ) -> FeedbackAttempt:
        if request.mode not in {"code", "repair"}:
            raise ValueError("HIP feedback response may only be applied from code or repair mode")
        if request.allowed_family not in TRANSFORM_FAMILIES:
            raise ValueError("the routed context requires measurement before a HIP patch")
        if response.get("mechanism_family") != request.allowed_family:
            raise ValueError("response mechanism_family does not match the selected skill")
        normalized_response = dict(response)
        provenance: dict[str, Any] = {
            "shape_scope": {
                "shape_id": request.shape.shape_id,
                "shape_values": list(request.shape.dims),
                "role": "candidate",
                "source_is_shape_specialized": True,
            },
            "agent_context_sha256": request.context_sha256,
            "selected_skill": request.route.selected_skill,
            "selected_axis": request.route.selected_axis,
            "route_evidence_ids": list(request.route.evidence_ids),
        }
        if isinstance(normalized_response.get("patch"), str) and normalized_response["patch"].strip():
            normalized = normalize_feedback_patch(normalized_response["patch"])
            normalized_response["patch"] = normalized.patch
            provenance["patch_normalization"] = normalized.to_dict()
        attempt = self.campaign.apply_response(
            parent_id,
            normalized_response,
            allowed_families=[request.allowed_family],
            provenance=provenance,
            shape_id=request.shape.shape_id,
        )
        return attempt
