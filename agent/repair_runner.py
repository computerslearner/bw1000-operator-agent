"""Resume-safe, fail-closed state handling for a future repair request.

This module deliberately has no network, device, compiler, or retry path.  It
only validates an immutable request receipt and reports whether a human may
resume after the service gate is repaired.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "repair-request-state-v1"
TERMINAL_FAILURE = "model_service_failure"
STATUSES = {"pending", "unknown", "response_received", "parsed", "blocked", TERMINAL_FAILURE}


def _sha(value: str | None, name: str, *, required: bool = False) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def request_state(*, request_id: str, parent_id: str, request_sha256: str,
                 attempt: int = 1, status: str = "pending",
                 response_sha256: str | None = None,
                 failure_class: str | None = None, run_id: str | None = None) -> dict[str, Any]:
    if not request_id or not parent_id:
        raise ValueError("request_id and parent_id are required")
    if not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be positive")
    if status not in STATUSES:
        raise ValueError("unknown repair request status")
    _sha(request_sha256, "request_sha256", required=True)
    _sha(response_sha256, "response_sha256")
    if status == TERMINAL_FAILURE:
        failure_class = TERMINAL_FAILURE
    if status in {"response_received", "parsed"} and response_sha256 is None:
        raise ValueError("a completed response requires response_sha256")
    return {
        "schema_version": SCHEMA_VERSION, "request_id": request_id,
        "parent_id": parent_id, "request_sha256": request_sha256,
        "response_sha256": response_sha256, "attempt": attempt,
        "status": status, "failure_class": failure_class,
        "run_id": run_id,
    }


def write_state(path: str | Path, state: dict[str, Any]) -> None:
    checked = request_state(**{k: state.get(k) for k in (
        "request_id", "parent_id", "request_sha256", "attempt", "status",
        "response_sha256", "failure_class", "run_id")})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(checked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_state(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported repair request state schema")
    checked = request_state(**{k: value.get(k) for k in (
        "request_id", "parent_id", "request_sha256", "attempt", "status",
        "response_sha256", "failure_class", "run_id")})
    if checked != value:
        raise ValueError("repair request state contains unregistered fields")
    return checked


def normalize_historical_state(state: dict[str, Any]) -> dict[str, Any]:
    """Import an old receipt without allowing HTTP 500 to become success."""
    if state.get("status") == "model_result_unknown" and (
            state.get("error_type") == "HTTPError"
            or (isinstance(state.get("http_status"), int) and state["http_status"] >= 500)):
        return request_state(request_id=state.get("request_id") or state.get("request_sha256", "unknown"),
                             parent_id=state.get("parent_id") or "unknown",
                             request_sha256=state["request_sha256"], attempt=state.get("attempt", 1),
                             status=TERMINAL_FAILURE, response_sha256=None,
                             failure_class=TERMINAL_FAILURE, run_id=state.get("run_id"))
    return request_state(request_id=state["request_id"], parent_id=state["parent_id"],
                         request_sha256=state["request_sha256"], attempt=state.get("attempt", 1),
                         status=state.get("status", "unknown"), response_sha256=state.get("response_sha256"),
                         failure_class=state.get("failure_class"), run_id=state.get("run_id"))


def startup_preflight(*, freeze_expected_sha256: str, freeze_actual_sha256: str,
                      branch: str, expected_branch: str, commit: str,
                      expected_commit: str, hardware_run_id: str,
                      snapshot_run_id: str, service_gate: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "freeze_unchanged": freeze_expected_sha256 == freeze_actual_sha256,
        "branch_matches": branch == expected_branch,
        "commit_matches": commit == expected_commit,
        "hardware_run_matches": hardware_run_id == snapshot_run_id,
        "service_gate": service_gate.get("real_repair_allowed") is True,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "reason": None if all(checks.values()) else "startup preflight blocked"}


def resume_report(state: dict[str, Any], *, service_gate: dict[str, Any]) -> dict[str, Any]:
    """Report only; never changes unknown/pending into a new request."""
    status = state.get("status")
    if status == TERMINAL_FAILURE or state.get("failure_class") == TERMINAL_FAILURE:
        return {"status": "blocked", "failure_class": TERMINAL_FAILURE,
                "retry": False, "reason": "HTTP 500 is permanently terminal"}
    if status in {"pending", "unknown"}:
        return {"status": "blocked", "failure_class": "model_service_failure",
                "retry": False, "reason": "pending/unknown receipt requires human review; automatic resend disabled"}
    if status not in {"response_received", "parsed"}:
        return {"status": "blocked", "failure_class": "controller_binding_error",
                "retry": False, "reason": "no complete generation response"}
    if service_gate.get("real_repair_allowed") is not True:
        return {"status": "blocked", "failure_class": "model_service_failure",
                "retry": False, "reason": "generation recovery gate is closed"}
    return {"status": "ready_for_binding", "retry": False,
            "reason": "receipt complete; compile still requires candidate binding"}


__all__ = ["SCHEMA_VERSION", "request_state", "write_state", "load_state", "normalize_historical_state",
           "startup_preflight", "resume_report"]
