"""Stable failure taxonomy shared by generation and dual-family selection."""

from __future__ import annotations

import re
from typing import Any


INFRA_PATTERNS = (
    re.compile(r"no such image", re.I),
    re.compile(r"docker.*(?:daemon|image|pull)", re.I),
    re.compile(r"device.*(?:admission|busy|unavailable|准入)", re.I),
    re.compile(r"(?:cuda|hip|hcu).*(?:out of memory|unavailable)", re.I),
)


def classify_failure(error: BaseException, *, stage: str, unknown_response: bool = False) -> str:
    """Classify an observed failure without changing the original exception."""

    if unknown_response:
        return "model_result_unknown"
    message = f"{type(error).__name__}: {error}"
    if any(pattern.search(message) for pattern in INFRA_PATTERNS):
        return "infrastructure_blocked"
    if stage in {"register", "evaluate"}:
        return "candidate_invalid"
    if stage == "generate":
        return "model_response_invalid"
    return "pipeline_failed"


def terminal_record(*, candidate_id: str | None, status: str, error: str | None = None,
                    stage: str | None = None, evidence: Any = None) -> dict[str, Any]:
    record = {
        "candidate_id": candidate_id,
        "status": status,
        "failure_class": status if status in {
            "candidate_invalid", "infrastructure_blocked", "selection_unresolved",
            "no_qualified_candidate", "model_result_unknown"
        } else None,
    }
    if error:
        record["error"] = error[:1800]
    if stage:
        record["stage"] = stage
    if evidence is not None:
        record["evidence"] = evidence
    return record
