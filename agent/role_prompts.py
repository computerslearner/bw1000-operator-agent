"""Compact Profile/Plan/Code/Debug role contracts for stage handoff."""

from __future__ import annotations

from typing import Any, Mapping


ROLE_FIELDS = {
    "profile": ("bottleneck", "evidence_ids", "unknowns", "affected_shapes", "candidate_scope", "falsification"),
    "plan": ("bottleneck", "mechanism", "single_change", "expected_observation", "candidate_scope", "stop_if"),
    "code": ("edits", "dispatch", "fallback", "affected_shapes", "risk_shapes", "candidate_scope"),
    "debug": ("failure_kind", "source_location", "minimal_fix", "candidate_scope", "remaining_unknowns", "stop_if"),
}


def role_contract(role: str) -> dict[str, Any]:
    if role not in ROLE_FIELDS:
        raise ValueError("unknown Agent role")
    return {
        "role": role,
        "required_fields": list(ROLE_FIELDS[role]),
        "output": "JSON object only",
        "evidence_rule": "cite existing evidence IDs and preserve unknown measurements",
    }


def build_role_prompts(stage_card: Mapping[str, Any]) -> dict[str, Any]:
    stage = stage_card.get("stage")
    if stage not in {"algorithm_structure", "parallel_mapping", "tiling_resource", "memory_pipeline", "dispatch_validation"}:
        raise ValueError("invalid stage card")
    return {
        role: {
            **role_contract(role),
            "stage": stage,
            "objective": stage_card.get("objective"),
            "allowed_changes": list(stage_card.get("allowed_changes", [])),
            "locked_decisions": list(stage_card.get("locked_decisions", [])),
            "shape_ids": list(stage_card.get("shape_ids", [])),
            "exit_rule": stage_card.get("exit_rule"),
        }
        for role in ROLE_FIELDS
    }
