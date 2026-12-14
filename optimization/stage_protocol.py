"""EGG-inspired stage cards for the existing multi-round campaign."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


STAGES = (
    "algorithm_structure", "parallel_mapping", "tiling_resource",
    "memory_pipeline", "dispatch_validation",
)
CANDIDATE_SCOPES = ("general", "shape_family", "diagnostic_only")

STAGE_RULES = {
    "algorithm_structure": {
        "allowed_changes": ("algorithm_family", "fusion", "reduction_structure"),
        "locked_decisions": ("dtype", "layout", "precision", "lifecycle"),
    },
    "parallel_mapping": {
        "allowed_changes": ("lane_mapping", "threads", "rows_per_block", "wave_count"),
        "locked_decisions": ("algorithm_family", "dtype", "layout", "precision"),
    },
    "tiling_resource": {
        "allowed_changes": ("BM", "BN", "BK", "LDS_layout", "rows_per_block"),
        "locked_decisions": ("algorithm_family", "lane_mapping", "dtype", "precision"),
    },
    "memory_pipeline": {
        "allowed_changes": ("vector_width", "pipeline_depth", "prefetch", "LDS_layout"),
        "locked_decisions": ("algorithm_family", "lane_mapping", "BM", "BN", "BK", "precision"),
    },
    "dispatch_validation": {
        "allowed_changes": ("dispatch_predicate", "fallback", "shape_variant"),
        "locked_decisions": ("numeric_contract", "parent_variants", "timing_boundary"),
    },
}


def build_stage_card(stage: str, task_key: str, shape_ids: Sequence[str], *, hardware_evidence_ids: Sequence[str] = ()) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError("unknown optimization stage")
    if not shape_ids or len(set(shape_ids)) != len(shape_ids):
        raise ValueError("stage card requires unique shape ids")
    rules = STAGE_RULES[stage]
    allowed = list(rules["allowed_changes"])
    if stage == "memory_pipeline" and task_key == "softmax_v1":
        allowed.append("exponential_storage")
    return {
        "version": "stage-card-v1", "stage": stage, "task_key": task_key,
        "objective": f"Improve the {stage} axis for the registered shapes",
        "shape_ids": list(shape_ids), "allowed_changes": allowed,
        "locked_decisions": list(rules["locked_decisions"]),
        "candidate_scope_options": list(CANDIDATE_SCOPES),
        "required_evidence": ["hardware_snapshot", "device_package", "correctness", "same_pci_a_a", "complete_call_wall"],
        "hardware_evidence_ids": list(hardware_evidence_ids),
        "exit_rule": "accept only if all affected shapes pass correctness and no confirmed risk shape regresses",
        "fallback": "parent candidate remains the fallback for every unqualified shape",
    }


def validate_stage_decision(decision: Mapping[str, Any], card: Mapping[str, Any]) -> None:
    required = {"stage", "role", "hypothesis", "affected_shapes", "unchanged_shapes", "risk_shapes", "candidate_scope", "stop_if"}
    if not required.issubset(decision):
        raise ValueError("stage decision is missing required structured fields")
    if decision["stage"] != card["stage"]:
        raise ValueError("stage decision does not match the active stage card")
    if decision["role"] not in ("profile", "plan", "code", "debug"):
        raise ValueError("unknown stage role")
    if decision["candidate_scope"] not in CANDIDATE_SCOPES:
        raise ValueError("unknown candidate scope")
    registered = set(card["shape_ids"])
    for key in ("affected_shapes", "unchanged_shapes", "risk_shapes"):
        values = decision[key]
        if (not isinstance(values, list) or len(values) != len(set(values))
                or not set(values).issubset(registered)):
            raise ValueError(f"{key} must reference registered shapes")
    if set(decision["affected_shapes"]).intersection(decision["unchanged_shapes"]):
        raise ValueError("affected and unchanged shapes overlap")
    if not decision["affected_shapes"] or set(decision["affected_shapes"] + decision["unchanged_shapes"]) != registered:
        raise ValueError("affected and unchanged shapes must partition the registered shapes")
    if not isinstance(decision["stop_if"], list) or not decision["stop_if"]:
        raise ValueError("stop_if must be a non-empty list")
