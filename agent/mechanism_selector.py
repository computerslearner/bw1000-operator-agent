"""Offline lightweight multi-round selector for the registered mechanism menu.

This module exercises the production chat request builder without dispatching
anything.  A fixture is injected at the response boundary, then passed
through the same model envelope decoder and the menu binding stub.  It never
compiles a candidate or records a device/performance result.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Iterable

from agent.controller_v2 import fingerprint, schema as full_proposal_schema
from agent.mechanism_menu import bind_menu_candidate, menu_for, parse_model_selection
from agent.hardware_evidence import snapshot_digest
from agent.model_backends import ChatCompletionsBackend


SELECTOR_SYSTEM = (
    "You are a bounded BW1000 mechanism selector. Return exactly one JSON object "
    "with one candidate_id from the supplied enum. Do not output parameters, "
    "hardware values, performance claims, prose, or extra fields."
)
SCHEMA_VERSION = "mechanism-selector-v1"


class SelectionError(ValueError):
    """A fixture could not pass the fail-closed selector boundary."""


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _eligible_candidates(menu: dict[str, Any]) -> list[dict[str, Any]]:
    return [candidate for candidate in menu["candidates"]
            if next(mechanism for mechanism in menu["mechanisms"]
                    if mechanism["mechanism_id"] == candidate["mechanism_id"])["status"]
            in {"allowed", "allowed_history"}]


def selection_schema(menu: dict[str, Any]) -> dict[str, Any]:
    """Use one flat candidate_id enum; no model-provided numeric fields."""
    candidates = _eligible_candidates(menu)
    if not candidates:
        raise SelectionError("no verified mechanism candidates are selectable")
    return {
        "type": "object",
        "properties": {"candidate_id": {
            "type": "string", "enum": [item["candidate_id"] for item in candidates],
        }},
        "required": ["candidate_id"],
        "additionalProperties": False,
    }


def selection_payload(*, task: str, shape_id: str, dims: list[int], dtype: str,
                      menu: dict[str, Any], parent: dict[str, Any],
                      bottleneck: str, feedback: dict[str, Any] | None,
                      tried_mechanisms: Iterable[str]) -> dict[str, Any]:
    """Construct the deliberately small user payload seen by the model."""
    eligible = _eligible_candidates(menu)
    return {
        "protocol": SCHEMA_VERSION,
        "task": task,
        "shape": {"id": shape_id, "dims": list(dims), "dtype": dtype},
        "hardware_bottleneck": bottleneck,
        "parent": {
            "id": parent["id"],
            "source_hash": parent["source_hash"],
            "semantic_contract_fingerprint": parent["semantic_contract_fingerprint"],
            "hardware_snapshot_digest": parent["hardware_snapshot_digest"],
        },
        "choices": [{"candidate_id": item["candidate_id"],
                     "mechanism_id": item["mechanism_id"],
                     "risk": item["known_risks"]}
                    for item in _choice_records(menu, eligible)
                    if item["mechanism_id"] not in set(tried_mechanisms)],
        "observed_feedback": copy.deepcopy(feedback),
    }


def _choice_records(menu: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for candidate in candidates:
        mechanism = next(item for item in menu["mechanisms"]
                         if item["mechanism_id"] == candidate["mechanism_id"])
        records.append({"candidate_id": candidate["candidate_id"],
                        "mechanism_id": candidate["mechanism_id"],
                        "known_risks": list(mechanism["known_failure_conditions"]),
                        "status": mechanism["status"]})
    return records


def build_request(*, config: dict[str, Any], payload: dict[str, Any],
                  menu: dict[str, Any]) -> dict[str, Any]:
    """Build the production Chat Completions body, without dispatching it."""
    cfg = dict(config)
    cfg["structured_output_transport"] = "response_format_v1"
    cfg.pop("compact_vllm_json", None)
    body = ChatCompletionsBackend().request(cfg, SELECTOR_SYSTEM, payload,
                                            selection_schema(menu))
    if "response_format" not in body or "structured_outputs" in body:
        raise SelectionError("selector did not use response_format_v1")
    return body


def inject_response(*, config: dict[str, Any], raw: bytes, expected_ids: set[str],
                    http_status: int = 200) -> dict[str, str]:
    """Decode exactly one fixture response; this function never retries."""
    if http_status != 200:
        raise SelectionError(f"model_service_failure:http_{http_status}")
    try:
        text, usage = ChatCompletionsBackend().decode(config, raw).text, None
        selection = parse_model_selection(json.loads(text))
    except Exception as exc:
        raise SelectionError(f"generation_schema_failure:{exc}") from exc
    if set(selection) != {"candidate_id"} or selection["candidate_id"] not in expected_ids:
        raise SelectionError("model_rejected:candidate_id is outside the request enum")
    return selection


def request_byte_comparison(*, config: dict[str, Any], payload: dict[str, Any],
                            menu: dict[str, Any]) -> dict[str, Any]:
    """Compare old full-proposal and new selector request bytes deterministically."""
    old = ChatCompletionsBackend().request(config, SELECTOR_SYSTEM, payload,
                                           full_proposal_schema())
    new = build_request(config=config, payload=payload, menu=menu)
    old_bytes, new_bytes = _json_bytes(old), _json_bytes(new)
    return {
        "old_request_sha256": _sha_bytes(old_bytes),
        "new_request_sha256": _sha_bytes(new_bytes),
        "old_request_bytes": len(old_bytes),
        "new_request_bytes": len(new_bytes),
        "old_response_format": "response_format" in old and "structured_outputs" not in old,
        "new_response_format": "response_format" in new and "structured_outputs" not in new,
        "old_transport": "response_format_v1" if "response_format" in old and "structured_outputs" not in old else "unexpected",
        "new_transport": "response_format_v1" if "response_format" in new and "structured_outputs" not in new else "unexpected",
        "old_required_fields": len(full_proposal_schema().get("required", [])),
        "new_required_fields": 1,
        "token_and_latency_real": False,
        "performance_claim": False,
    }


def _fixture_envelope(config: dict[str, Any], selection: dict[str, Any]) -> bytes:
    return _json_bytes({
        "id": "simulated-selection",
        "model": config["name"],
        "choices": [{"message": {"content": json.dumps(selection, ensure_ascii=False,
                                                   separators=(",", ":"))},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })


def run_offline_rounds(*, config: dict[str, Any], task: str, shape_id: str,
                       dims: list[int], dtype: str, bottleneck: str,
                       parent: dict[str, Any], semantic_contract: dict[str, Any],
                       parent_schedule: dict[str, Any], hardware_snapshot: dict[str, Any],
                       responses: list[dict[str, Any]], observations: list[dict[str, Any]],
                       controller_revision: str) -> dict[str, Any]:
    """Replay at most two rounds with injected responses and explicit stop rules."""
    menu = menu_for(task, shape_id, dims)
    if parent.get("semantic_contract_fingerprint") != fingerprint(semantic_contract):
        raise SelectionError("parent semantic contract fingerprint mismatch")
    if parent.get("hardware_snapshot_digest") != snapshot_digest(hardware_snapshot):
        raise SelectionError("parent hardware snapshot digest mismatch")
    if task == "reduce_sum_v1":
        return {"task": task, "shape_id": shape_id, "rounds": [],
                "stop_reason": "no_registered_feedback_response", "simulated": True,
                "model_requests": 0, "simulated_rounds": 0, "compile_allowed": False, "device_runs": 0}
    if len(responses) > 2 or len(observations) > 2:
        raise SelectionError("selector budget is at most two offline rounds")
    records: list[dict[str, Any]] = []
    tried: list[str] = []
    current_parent = copy.deepcopy(parent)
    for index, response in enumerate(responses):
        feedback = observations[index] if index < len(observations) else None
        payload = selection_payload(task=task, shape_id=shape_id, dims=dims, dtype=dtype,
                                    menu=menu, parent=current_parent, bottleneck=bottleneck,
                                    feedback=feedback, tried_mechanisms=tried)
        body = build_request(config=config, payload=payload, menu=menu)
        allowed = {item["candidate_id"] for item in _eligible_candidates(menu)
                   if item["mechanism_id"] not in set(tried)}
        try:
            if isinstance(response, dict) and response.get("status") == "unknown":
                raise SelectionError("unknown_response_outcome:no_retry")
            status = int(response.get("http_status", 200)) if isinstance(response, dict) else 200
            raw = response.get("raw", b"") if isinstance(response, dict) and "raw" in response else _fixture_envelope(config, response)
            if status != 200:
                inject_response(config=config, raw=raw, expected_ids=allowed, http_status=status)
            selection = inject_response(config=config, raw=raw, expected_ids=allowed)
            bound = bind_menu_candidate(
                task=task, shape_id=shape_id, dims=dims, selection=selection,
                hardware_snapshot=hardware_snapshot, parent_id=current_parent["id"],
                parent_source_hash=current_parent["source_hash"],
                semantic_contract=semantic_contract, parent_schedule=parent_schedule,
                controller_revision=controller_revision, used_candidate_ids=set())
            record = {"round": index + 1, "request": body, "request_sha256": _sha_bytes(_json_bytes(body)),
                      "selection": selection, "binding": bound, "observed": feedback,
                      "status": "simulated_bound", "simulated": True,
                      "model_selected_real": False, "compile_allowed": False, "device_runs": 0}
            records.append(record)
            candidate = next(item for item in menu["candidates"]
                             if item["candidate_id"] == bound["candidate_id"])
            tried.append(candidate["mechanism_id"])
            speedup = (feedback or {}).get("speedup")
            if isinstance(speedup, (int, float)) and speedup >= 1.03:
                return {"task": task, "shape_id": shape_id, "rounds": records,
                        "stop_reason": "qualified_early_stop", "simulated": True,
                        "model_requests": 0, "simulated_rounds": len(records), "compile_allowed": False, "device_runs": 0}
            if index + 1 < len(responses):
                current_parent = copy.deepcopy(parent)
        except SelectionError as exc:
            records.append({"round": index + 1, "status": "stopped", "failure": str(exc),
                            "simulated": True, "model_selected_real": False,
                            "compile_allowed": False, "device_runs": 0})
            return {"task": task, "shape_id": shape_id, "rounds": records,
                    "stop_reason": "fail_closed_no_retry", "simulated": True,
                    "model_requests": 0, "simulated_rounds": len(records), "compile_allowed": False, "device_runs": 0}
    return {"task": task, "shape_id": shape_id, "rounds": records,
            "stop_reason": "budget_exhausted_parent_retained", "simulated": True,
            "model_requests": 0, "simulated_rounds": len(records), "compile_allowed": False, "device_runs": 0}


__all__ = ["SCHEMA_VERSION", "SELECTOR_SYSTEM", "SelectionError", "selection_schema",
           "selection_payload", "build_request", "inject_response", "request_byte_comparison",
           "run_offline_rounds"]
