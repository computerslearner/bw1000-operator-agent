"""Strict post-response admission: transport success is never a fact guarantee."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .controller_v2 import fingerprint, validate_proposal


def _sha(value: Any, name: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")


def validate_model_proposal(proposal: dict[str, Any], *, task: str, shape: str,
                            allowed_mechanisms: set[str] | list[str],
                            parent_id: str, parent_source_hash: str,
                            parent_semantic: dict[str, Any], parent_schedule: dict[str, Any],
                            hardware_evidence_ids: set[str] | list[str],
                            candidate_schedule: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate a model response after JSON transport and before compilation."""
    if not isinstance(proposal, dict):
        raise ValueError("model_rejected: proposal must be an object")
    if proposal.get("action") == "noop":
        return {"status": "stop", "reason": proposal.get("proof_obligations", [])}
    required = {"action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
                "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations",
                "parent_id", "parent_source_hash", "semantic_contract", "execution_schedule"}
    missing = required - set(proposal)
    if missing:
        raise ValueError("model_rejected: missing " + ",".join(sorted(missing)))
    if proposal["parent_id"] != parent_id or proposal["parent_source_hash"] != parent_source_hash:
        raise ValueError("model_rejected: parent hash mismatch")
    _sha(parent_source_hash, "parent_source_hash")
    if proposal["mechanism"] not in set(allowed_mechanisms):
        raise ValueError("model_rejected: mechanism outside allowed menu")
    if proposal["shape_ids"] != [shape]:
        raise ValueError("model_rejected: shape mismatch")
    prediction = proposal["resource_prediction"]
    if prediction.get("source") not in {"prediction", "measured", "unavailable"}:
        raise ValueError("model_rejected: invalid resource source")
    if prediction.get("source") == "prediction" and prediction.get("measured") is True:
        raise ValueError("model_rejected: prediction marked measured")
    for edit in proposal["edits"]:
        required_edit = {"file", "unique_anchor", "old_hash", "new_text", "expected_match_count"}
        if set(edit) != required_edit or edit["expected_match_count"] != 1:
            raise ValueError("model_rejected: invalid edit fields")
        _sha(edit["old_hash"], "edit.old_hash")
        if any(bad in edit["new_text"] for bad in ("import_source", "__import__", "exec(", "eval(")):
            raise ValueError("model_rejected: forbidden API")
    if fingerprint(proposal["semantic_contract"]) != fingerprint(parent_semantic):
        raise ValueError("model_rejected: semantic contract changed")
    schedule = candidate_schedule or proposal["execution_schedule"]
    if fingerprint(schedule) == fingerprint(parent_schedule):
        raise ValueError("model_rejected: execution schedule did not change")
    checked = validate_proposal(
        {k: proposal[k] for k in ("action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
                                  "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations")},
        task=task, shape_ids={shape}, hardware_evidence_ids=hardware_evidence_ids,
        parent_semantic=parent_semantic, candidate_semantic=parent_semantic,
        parent_schedule=parent_schedule, candidate_schedule=schedule)
    return {"status": "model_admitted_to_binding", "proposal_fingerprint": checked["proposal_fingerprint"],
            "semantic_contract_fingerprint": fingerprint(parent_semantic),
            "execution_schedule_fingerprint": fingerprint(schedule),
            "generation_source": "model"}


__all__ = ["validate_model_proposal"]
