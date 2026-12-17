"""Fail-closed health/schema probe for the model service."""
from __future__ import annotations

import hashlib
import json
from typing import Any


HEALTH_SCHEMA = {
    "type": "object",
    "properties": {
        "service": {"const": "health-check"}, "ready": {"type": "boolean"},
        "ok": {"type": "boolean"}, "status": {"type": "string"},
        "model": {"type": "string"}, "model_id": {"type": "string"},
        "version": {"type": "string"}, "usage": {"type": "object"},
        "service_seconds": {"type": "number"}, "request_id": {"type": "string"},
    },
    "required": ["service"], "additionalProperties": False,
}

GENERATION_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["model", "choices", "usage"],
    "properties": {"model": {"type": "string"}, "choices": {"type": "array"},
                   "usage": {"type": "object"}},
    "additionalProperties": True,
}


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def request_body(model: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "只做健康检查，返回 health JSON。"},
            {"role": "user", "content": "health/schema preflight; no algorithm request"},
        ],
        "max_tokens": 64, "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"json": HEALTH_SCHEMA, "disable_any_whitespace": True},
    }


def request_identity(body: dict[str, Any]) -> dict[str, Any]:
    raw = canonical(body)
    return {"request_sha256": hashlib.sha256(raw).hexdigest(), "request_bytes": len(raw)}


def token_fields(usage: Any) -> dict[str, int | None]:
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details") or {}
    result = {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }
    for key, value in result.items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"invalid token field: {key}")
    return result


def parse_health_response(raw: bytes, *, expected_model: str, http_status: int = 200) -> dict[str, Any]:
    if http_status != 200:
        raise ValueError(f"HTTP status {http_status}")
    data = json.loads(raw)
    if data.get("model") != expected_model:
        raise ValueError("model identity differs from configuration")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("health response choices schema mismatch")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("health response content missing")
    payload = json.loads(content)
    if payload.get("service") != "health-check":
        raise ValueError("health response JSON schema mismatch")
    ready = payload.get("ready", payload.get("ok"))
    if ready is not True:
        raise ValueError("health response ready is not true")
    usage = token_fields(data.get("usage") or payload.get("usage") or {})
    if any(value is None for value in usage.values()):
        raise ValueError("health response token fields incomplete")
    payload = dict(payload, ready=True, readiness_source="ready" if "ready" in payload else "ok_alias")
    return {"model": data["model"], "response_id": data.get("id"),
            "health": payload, "tokens": usage, "finish_reason": choices[0].get("finish_reason")}


def parse_response(raw: bytes, *, expected_model: str, http_status: int = 200) -> dict[str, Any]:
    """Backward-compatible health parser name."""
    return parse_health_response(raw, expected_model=expected_model, http_status=http_status)


def parse_generation_response(raw: bytes, *, expected_model: str,
                              proposal_fields: set[str]) -> dict[str, Any]:
    data = json.loads(raw)
    if data.get("model") != expected_model:
        raise ValueError("generation response model identity differs")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("generation response choices schema mismatch")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("generation response proposal missing")
    proposal = json.loads(content)
    if set(proposal) != set(proposal_fields):
        raise ValueError("generation proposal fields mismatch")
    usage = token_fields(data.get("usage"))
    if any(value is None for value in usage.values()):
        raise ValueError("generation response token fields incomplete")
    return {"model": data["model"], "response_id": data.get("id"),
            "proposal": proposal, "tokens": usage}


def validate_generation_request_state(state: dict[str, Any], *, request_sha256: str,
                                      response_sha256: str) -> dict[str, Any]:
    if state.get("status") not in {"parsed", "response_received"}:
        raise ValueError("generation request-state is not complete")
    if state.get("request_sha256") != request_sha256 or state.get("response_sha256") != response_sha256:
        raise ValueError("generation request-state hash mismatch")
    return state


def error_summary(error: Any, body: bytes | None = None) -> str:
    text = ""
    if body:
        text = body.decode("utf-8", errors="replace")
    if not text and error is not None:
        text = str(error)
    return " ".join(text.split())[:500]


def metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    health_pass = sum(r.get("health_pass") is True for r in records)
    schema_pass = sum(r.get("response_schema_pass") is True for r in records)
    failures = sum(r.get("failure_class") == "model_service_failure" for r in records)
    return {
        "model_health_pass_rate": health_pass / total if total else None,
        "response_schema_pass_rate": schema_pass / total if total else None,
        "model_service_failure_rate": failures / total if total else None,
        "model_request_cost": {"requests": total,
                               "input_tokens": sum(r.get("input_tokens") or 0 for r in records),
                               "output_tokens": sum(r.get("output_tokens") or 0 for r in records),
                               "reasoning_tokens": sum(r.get("reasoning_tokens") or 0 for r in records),
                               "service_seconds": sum(r.get("service_seconds") or 0 for r in records)},
    }


__all__ = ["HEALTH_SCHEMA", "GENERATION_RESPONSE_SCHEMA", "request_body", "request_identity", "token_fields",
           "parse_health_response", "parse_response", "parse_generation_response",
           "validate_generation_request_state", "error_summary", "metrics"]
