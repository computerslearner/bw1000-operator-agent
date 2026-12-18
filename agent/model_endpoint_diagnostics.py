"""Read-only endpoint/protocol diagnostics; never opens a network connection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def _model_config(config: dict[str, Any]) -> dict[str, Any]:
    """Accept either the source config or its nested model object."""
    model = config.get("model") if isinstance(config.get("model"), dict) else config
    if not isinstance(model, dict) or not model.get("base_url"):
        raise ValueError("model endpoint configuration is missing base_url")
    return model


def _base_url(config: dict[str, Any], role: str) -> str:
    model = _model_config(config)
    role_key = f"{role}_base_url"
    role_value = model.get(role_key)
    if role_value is None and isinstance(model.get(f"{role}_endpoint"), dict):
        role_value = model[f"{role}_endpoint"].get("url")
    return str(role_value or model["base_url"]).rstrip("/")


def endpoint_descriptor(config: dict[str, Any], role: str) -> dict[str, Any]:
    model = _model_config(config)
    url = _base_url(config, role) + "/chat/completions"
    configured_headers = model.get("headers") if isinstance(model.get("headers"), dict) else {}
    descriptor = {
        "endpoint_role": role,
        "endpoint_url": url,
        "endpoint_url_sha256": hashlib.sha256(url.encode()).hexdigest(),
        "method": "POST", "content_type": "application/json",
        "timeout_seconds": model.get("timeout_seconds"),
        "model": model.get("name"), "model_version": model.get("version"),
        "api": model.get("api", "chat_completions"),
        "headers": {"Content-Type": "application/json",
                     "Authorization": "present" if ("Authorization" in configured_headers
                                                      or model.get("api_key_env"))
                     else "environment-only"},
    }
    descriptor["config_sha256"] = hashlib.sha256(canonical(descriptor)).hexdigest()
    return descriptor


def classify_historical_request(state: dict[str, Any]) -> dict[str, Any]:
    status = state.get("status")
    error = state.get("error_type")
    http_status = state.get("http_status")
    failure = ("model_service_failure"
               if (isinstance(http_status, int) and http_status >= 500)
               or status == "model_result_unknown" or error in {"HTTPError", "TimeoutError"}
               else None)
    return {
        "status": status, "failure_class": failure, "http_status": state.get("http_status"),
        "request_sha256": state.get("request_sha256"), "response_sha256": state.get("response_sha256"),
        "error_body_summary": state.get("error_body_summary"),
        "service_seconds": state.get("service_seconds", state.get("seconds")),
        "input_tokens": state.get("input_tokens"),
        "output_tokens": state.get("output_tokens", 0),
        "reasoning_tokens": state.get("reasoning_tokens", 0),
        "model_id": state.get("model") or state.get("model_id"),
    }


def diagnostics(config: dict[str, Any], request_states: dict[str, dict[str, Any]]) -> dict[str, Any]:
    health = endpoint_descriptor(config, "health")
    generation = endpoint_descriptor(config, "generation")
    history = {name: classify_historical_request(state) for name, state in request_states.items()}
    failures = sum(v.get("failure_class") == "model_service_failure" for v in history.values())
    endpoint_mismatch = health["endpoint_url"] != generation["endpoint_url"]
    model = _model_config(config)
    return {
        "kind": "model-endpoint-diagnostics",
        "network_called": False,
        "endpoints": {"health": health, "generation": generation},
        "historical_requests": history,
        "model_id": model.get("name"), "model_version": model.get("version"),
        "diagnosis": {
            "endpoint_mismatch": endpoint_mismatch,
            "generation_service_failures": failures,
            "error_body_available": any(bool(v.get("error_body_summary")) for v in history.values()),
            "endpoint_available": failures == 0,
            "cause_assessment": {
                "wrong_endpoint": "ruled_out_by_config_match" if not endpoint_mismatch else "possible",
                "request_body_fields": "unknown_request_state_does_not_retain_body",
                "rate_limit": "unknown_no_http_status_or_error_body",
                "model_unavailable": "unknown_no_http_status_or_error_body",
                "proxy_layer": "unknown_no_http_status_or_error_body",
                "evidence_limit": "historical request-state contains HTTPError but omits status and response body",
            },
            "next_action": "stop_until_generation_endpoint_recovers" if failures else "generation_schema_preflight_required",
        },
        "model_health_pass": None,
        "generation_schema_pass": None,
        "endpoint_available": failures == 0,
        "formal_repair_allowed": False,
        "old_freeze_modified": False,
    }


__all__ = ["endpoint_descriptor", "classify_historical_request", "diagnostics"]
