"""Single-model, shape-aware HIP Agent context and output contracts.

The same model is used in short diagnosis, plan, code, repair and decision
modes.  The controller loads one shape card and one skill card per turn instead
of exposing every expert prompt and the complete campaign transcript.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from optimization.hip_metric_router import ShapeRoute, route_shape_optimization
from optimization.hip_shape_regimes import ShapeDescriptor
from optimization.hip_skill_cards import HIPSkillCard, get_skill_card


MODES = frozenset({"diagnosis", "plan", "code", "repair", "decision"})

DECISION_FIELDS = frozenset({"decision", "target_shape", "reason", "evidence_ids", "next_action", "fallback"})


@dataclass(frozen=True)
class ShapeBoardRow:
    shape_id: str
    regime_id: str
    candidate_id: str
    status: str
    speedup: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "regime_id": self.regime_id,
            "candidate_id": self.candidate_id,
            "status": self.status,
            "speedup": self.speedup,
        }


def compact_shape_board(rows: Sequence[Mapping[str, Any] | ShapeBoardRow]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, ShapeBoardRow):
            result.append(row.to_dict())
            continue
        required = {"shape_id", "regime_id", "candidate_id", "status"}
        if not required.issubset(row):
            raise ValueError(f"shape board row lacks fields: {sorted(required - set(row))}")
        result.append({key: row.get(key) for key in ("shape_id", "regime_id", "candidate_id", "status", "speedup")})
    return result


def _validate_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown HIP single-Agent mode: {mode}")


def build_shape_agent_context(
    *,
    mode: str,
    descriptor: ShapeDescriptor,
    route: ShapeRoute,
    parent: Mapping[str, Any],
    profile_card: Mapping[str, Any],
    hardware_card: Mapping[str, Any],
    task_contract: Mapping[str, Any],
    shape_board: Sequence[Mapping[str, Any] | ShapeBoardRow] = (),
    history_summary: Sequence[Mapping[str, Any]] = (),
    failure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_mode(mode)
    skill = get_skill_card(route.selected_skill if mode != "repair" else "repair")
    if mode == "code" and not isinstance(parent.get("source"), str):
        raise ValueError("code mode requires the complete parent HIP source")
    context = {
        "schema_version": "hip-single-agent-context-v1",
        "mode": mode,
        "shape": descriptor.to_dict(),
        "shape_board": compact_shape_board(shape_board),
        "route": route.to_dict(),
        "skill_card": skill.to_dict(),
        "parent": {
            "candidate_id": parent.get("candidate_id"),
            "parent_id": parent.get("parent_id"),
            "source_sha256": parent.get("source_sha256"),
            # The model must inspect the exact generated HIP before choosing a
            # route.  The context stays bounded by sending one source and one
            # shape per turn, while code/repair modes retain the same source
            # for patch emission.
            "source": parent.get("source"),
            "shape_scope": parent.get("shape_scope"),
        },
        "profile_card": dict(profile_card),
        "hardware_card": dict(hardware_card),
        "task_contract": dict(task_contract),
        "history_summary": [dict(row) for row in history_summary],
        "failure": dict(failure) if failure else None,
        "constraints": {
            "one_model_service": True,
            "one_skill_card_per_turn": True,
            "one_axis_per_attempt": True,
            "shape_scope_locked": True,
            "correctness_before_timing": True,
            "unknown_metrics_must_remain_unknown": True,
            "host_abi_locked": True,
        },
    }
    return context


def build_routed_context(
    *,
    mode: str,
    descriptor: ShapeDescriptor,
    profile: Mapping[str, Any],
    parent: Mapping[str, Any],
    hardware_card: Mapping[str, Any],
    task_contract: Mapping[str, Any],
    shape_board: Sequence[Mapping[str, Any] | ShapeBoardRow] = (),
    history_summary: Sequence[Mapping[str, Any]] = (),
    failure: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ShapeRoute]:
    route = route_shape_optimization(descriptor=descriptor, profile=profile)
    context = build_shape_agent_context(
        mode=mode, descriptor=descriptor, route=route, parent=parent,
        profile_card=route.metric_card.to_dict() if route.metric_card else {},
        hardware_card=hardware_card, task_contract=task_contract,
        shape_board=shape_board, history_summary=history_summary, failure=failure,
    )
    return context, route


def parse_diagnosis(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(payload) if isinstance(payload, str) else dict(payload)
    required = {"target_shape", "regime", "bottleneck_hypothesis", "confidence", "selected_axis", "selected_skill", "evidence_ids", "unknown_fields"}
    if set(value) != required:
        raise ValueError(f"diagnosis fields must be exactly {sorted(required)}")
    if not all(isinstance(value[key], str) and value[key] for key in required - {"evidence_ids", "unknown_fields"}):
        raise ValueError("diagnosis text fields must be non-empty strings")
    for key in ("evidence_ids", "unknown_fields"):
        if not isinstance(value[key], list) or not all(isinstance(item, str) and item for item in value[key]):
            raise ValueError(f"diagnosis {key} must be a list of strings")
    return value


def parse_strategy(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(payload) if isinstance(payload, str) else dict(payload)
    required = {"target_shapes", "candidate_scope", "mechanism", "selected_axis", "source_regions", "expected_changes", "falsification", "fallback"}
    if set(value) != required:
        raise ValueError(f"strategy fields must be exactly {sorted(required)}")
    if value["candidate_scope"] not in {"shape_specific", "regime_family", "global"}:
        raise ValueError("invalid candidate scope")
    for key in ("target_shapes", "source_regions", "expected_changes", "falsification"):
        if not isinstance(value[key], list) or not all(isinstance(item, str) and item for item in value[key]):
            raise ValueError(f"strategy {key} must be a list of strings")
    if not isinstance(value["fallback"], str) or not value["fallback"].strip():
        raise ValueError("strategy fallback must be non-empty")
    return value


def parse_decision(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(payload) if isinstance(payload, str) else dict(payload)
    if set(value) != DECISION_FIELDS:
        raise ValueError(f"decision fields must be exactly {sorted(DECISION_FIELDS)}")
    if value["decision"] not in {"promote", "retain_g0", "request_measurement", "stop"}:
        raise ValueError("invalid single-Agent decision")
    if not isinstance(value["target_shape"], str) or not value["target_shape"]:
        raise ValueError("decision target_shape must be non-empty")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("decision reason must be non-empty")
    if not isinstance(value["fallback"], str) or not value["fallback"].strip():
        raise ValueError("decision fallback must be non-empty")
    if not isinstance(value["next_action"], str) or not value["next_action"].strip():
        raise ValueError("decision next_action must be non-empty")
    if not isinstance(value["evidence_ids"], list) or not all(isinstance(item, str) and item for item in value["evidence_ids"]):
        raise ValueError("decision evidence_ids must be a list of strings")
    return value
