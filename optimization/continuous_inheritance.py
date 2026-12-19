"""State and validation helpers for a continuously inherited source campaign.

The normal source campaign keeps the original baseline as the model parent.  That
is useful for attribution, but it prevents a later turn from seeing the accepted
winner.  This module defines the small, serialisable state needed by the opt-in
continuous mode.  It deliberately contains no device calls.  Device evaluation
remains in ``agent.source_scoring`` and this module only decides which verified
candidate is allowed to become the next parent.
"""

from __future__ import annotations

import time
from typing import Any, Mapping


VERSION = "continuous-inheritance-v1"
STAGE_SEQUENCE = (
    "algorithm_structure",
    "parallel_mapping",
    "tiling_resource",
    "memory_pipeline",
    "dispatch_validation",
)
ACCEPTED_OUTCOMES = {"confirmed"}


def enabled(spec: Mapping[str, Any] | None) -> bool:
    """Return whether the campaign explicitly opts into continuous inheritance."""

    inheritance = spec.get("inheritance", {}) if isinstance(spec, Mapping) else {}
    return isinstance(inheritance, Mapping) and (
        inheritance.get("mode") == VERSION or inheritance.get("version") == VERSION
    )


def initial_lineage(candidate_id: str, stage: str) -> dict[str, Any]:
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("initial candidate id is required")
    if stage not in STAGE_SEQUENCE:
        raise ValueError("unknown inheritance stage")
    return {
        "version": VERSION,
        "mode": VERSION,
        "root_g0_id": candidate_id,
        "incumbent_id": candidate_id,
        "stage": stage,
        "stage_index": STAGE_SEQUENCE.index(stage),
        "rounds": [],
    }


def lineage(state: Mapping[str, Any]) -> dict[str, Any]:
    current = state.get("lineage")
    if not isinstance(current, dict) or current.get("version") != VERSION:
        raise ValueError("continuous campaign lineage is missing or has a wrong version")
    return current


def current_parent(state: Mapping[str, Any]) -> str:
    if enabled(state.get("spec")):
        return str(lineage(state)["incumbent_id"])
    return str(state["best"])


def require_parent(state: Mapping[str, Any], parent_id: str) -> None:
    """Reject a patch based on an older candidate when continuous mode is active."""

    if not enabled(state.get("spec")):
        return
    expected = current_parent(state)
    if parent_id != expected:
        raise ValueError(f"continuous campaign requires the current incumbent parent {expected}")


def begin_round(state: dict[str, Any], *, parent_id: str, stage: str, action: str) -> dict[str, Any]:
    require_parent(state, parent_id)
    if stage not in STAGE_SEQUENCE:
        raise ValueError("unknown inheritance stage")
    item = {
        "round": len(lineage(state)["rounds"]) + 1,
        "stage": stage,
        "parent_id": parent_id,
        "action": action,
        "child_id": None,
        "outcome": "pending",
    }
    lineage(state)["rounds"].append(item)
    return item


def finish_round(
    state: dict[str, Any],
    *,
    parent_id: str,
    child_id: str | None,
    outcome: str,
    evidence: Any = None,
) -> dict[str, Any]:
    """Record a device result and promote only a fully confirmed child.

    Failed, equivalent, unstable and target-only candidates stay in the history
    while the previous incumbent remains the parent for the next model request.
    """

    require_parent(state, parent_id)
    if not lineage(state)["rounds"]:
        raise ValueError("round has not been started")
    round_record = lineage(state)["rounds"][-1]
    if round_record["parent_id"] != parent_id or round_record["outcome"] != "pending":
        raise ValueError("round result does not match the pending parent")
    if child_id is not None and not isinstance(child_id, str):
        raise ValueError("child_id must be a string or null")
    round_record.update(child_id=child_id, outcome=outcome)
    if evidence is not None:
        round_record["evidence"] = evidence
    promoted = outcome in ACCEPTED_OUTCOMES and child_id is not None
    if promoted:
        lineage(state)["incumbent_id"] = child_id
        state["best"] = child_id
    round_record["promoted"] = promoted
    return round_record


def next_stage(stage: str) -> str | None:
    if stage not in STAGE_SEQUENCE:
        raise ValueError("unknown inheritance stage")
    index = STAGE_SEQUENCE.index(stage) + 1
    return STAGE_SEQUENCE[index] if index < len(STAGE_SEQUENCE) else None


def advance_stage(state: dict[str, Any]) -> str:
    """Move a stopped/paused campaign to the next stage in place.

    Budgets are per stage.  The accepted incumbent and the root G0 stay in the
    same lineage, while the new stage starts with a fresh Profile requirement.
    """

    if not enabled(state.get("spec")):
        raise ValueError("stage transitions require continuous inheritance")
    if state.get("pending") is not None or state.get("status") not in ("ready", "stopped"):
        raise ValueError("stage transition requires a campaign with no pending action")
    current = lineage(state)["stage"]
    following = next_stage(current)
    if following is None:
        raise ValueError("campaign is already at the final stage")
    lineage(state)["stage"] = following
    lineage(state)["stage_index"] = STAGE_SEQUENCE.index(following)
    state["spec"]["active_stage"] = following
    state["spec"]["inheritance"]["stage"] = following
    state.setdefault("stage_history", []).append({
        "from": current,
        "to": following,
        "incumbent_id": lineage(state)["incumbent_id"],
        "profile_refresh_required": True,
    })
    state["used"] = {key: 0 for key in state.get("used", {})}
    state["started"] = time.time()
    state["status"] = "ready"
    return following


def handoff(state: Mapping[str, Any]) -> dict[str, Any]:
    """Build a new-stage handoff without mutating the current campaign."""

    current = lineage(state)
    stage = current["stage"]
    return {
        "version": VERSION,
        "root_g0_id": current["root_g0_id"],
        "current_incumbent_id": current["incumbent_id"],
        "completed_stage": stage,
        "next_stage": next_stage(stage),
        "profile_refresh_required": True,
        "parent_source_must_equal": current["incumbent_id"],
        "rounds": len(current["rounds"]),
        "stage_history": list(state.get("stage_history", [])),
    }

