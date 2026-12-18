"""Issue one bounded real generation probe and fail closed on every error."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

try:
    from agent.schema_compat import compatibilize_schema, validate_proposal_contract
    from agent.controller_v2 import schema as controller_schema
except ModuleNotFoundError:  # isolated server probe source package
    from schema_compat import compatibilize_schema, validate_proposal_contract
    from controller_v2 import schema as controller_schema


PROPOSAL_FIELDS = {"action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
                   "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations"}
CONTEXT_FIELDS = {"semantic_contract", "execution_schedule", "lineage", "hardware_evidence", "shape_guard"}
RESPONSE_FIELDS = PROPOSAL_FIELDS | CONTEXT_FIELDS
TASKS = {
    "layernorm_compat_v1": {"shape": "L02", "dims": [2048, 4096],
                             "mechanisms": ["vectorized_load", "reduction_mapping"],
                             "parent": "8760f256ceb51a3df34d6d43dd4d0ec12aebaf9452c861056b636644276930b4",
                             "semantic": {"dtype": "fp16", "layout": "contiguous", "axis": 1}},
    "matmul_v1": {"shape": "L02", "dims": [1024, 1024, 1024],
                   "mechanisms": ["lds_reuse", "mma", "pipeline"],
                   "parent": "b9cd9f4102301f835861ddd2b060189f5a2ade200b3f89903e5355d9fcf3b48f",
                   "semantic": {"dtype": "fp16", "layout": "contiguous", "axis": "K"}},
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _usage(value):
    value = value if isinstance(value, dict) else {}
    details = value.get("completion_tokens_details") or {}
    result = {"input_tokens": value.get("prompt_tokens"),
              "output_tokens": value.get("completion_tokens"),
              "reasoning_tokens": details.get("reasoning_tokens"),
              "total_tokens": value.get("total_tokens")}
    if any(v is None or type(v) is not int or v < 0 for v in result.values()):
        raise ValueError("generation usage fields incomplete")
    return result


def schema(task: str) -> dict:
    # Keep the probe wire contract identical to the controller consumer. The
    # earlier probe maintained a second, weaker schema and therefore allowed
    # `{}` edits and an unconstrained resource_prediction object to reach the
    # model. Task-specific mechanism, route and shape constraints are layered
    # onto the shared Proposal v2 schema before it reaches qwen-vLLM.
    contract = copy.deepcopy(controller_schema())
    properties = contract["properties"]
    properties["action"] = {"type": "string", "enum": ["repair", "noop"]}
    properties["mechanism"] = {"type": "string", "enum": list(TASKS[task]["mechanisms"])}
    properties["route"] = {"type": "string", "enum": ["repair_performance"]}
    properties["shape_ids"] = {
        "type": "array", "items": {"type": "string", "enum": [TASKS[task]["shape"]]},
        "minItems": 1, "maxItems": 1,
    }
    prediction = properties["resource_prediction"]
    bounds = {
        "waves": (1, 80), "threads": (1, 1024), "LDS": (0, 65536),
        "registers": (1, 512), "occupancy": (0, 1),
    }
    for key, (minimum, maximum) in bounds.items():
        prediction["properties"][key] = {
            "type": "array", "items": {"type": "number", "minimum": minimum, "maximum": maximum},
            "minItems": 2, "maxItems": 2,
        }
    schedule_keys = {
        "tile", "wave", "block", "grid", "vectorization", "lds", "LDS",
        "mma", "mfma", "pipeline", "stage", "stages", "register",
        "registers", "launch", "threads", "num_stages", "grid_block_tile",
        "vectorized_load", "reduction_mapping",
    }
    properties["expected_schedule_delta"] = {
        "type": "object",
        "properties": {key: {} for key in sorted(schedule_keys)},
        "additionalProperties": False,
    }
    return contract


def request_body(config: dict, task: str, request_id: str) -> dict:
    spec = TASKS[task]
    prompt = {
        "request_id": request_id, "parent_candidate": "F", "parent_candidate_hash": spec["parent"],
        "task": task, "shape": spec["shape"], "dims": spec["dims"],
        "dtype": spec["semantic"]["dtype"], "layout": spec["semantic"]["layout"],
        "reduction_axis": spec["semantic"]["axis"], "allowed_mechanisms": spec["mechanisms"],
        "hardware_evidence": {"platform": "BW1000", "pci": "0000:86:00.0", "arch": "gfx936",
            "wavefront": 64, "compute_units": 80, "image_digest": "sha256:1dcedaa3229a479a7345d3ee014966b9c24fbdeeebb8dee572665eaf0cbbd67d",
            "grid_block_tile": "must be specified by proposal", "resource_source": "prediction or unavailable"},
        "contract": "semantic contract unchanged; execution schedule may change",
        "stop": "output noop if no new legal mechanism; do not use threads-only or unknown API",
        "resource_prediction_rule": "waves, threads, LDS, registers and occupancy must each be [lower, upper] with lower <= upper. Legal ranges are waves 1..80, threads 1..1024, LDS 0..65536 bytes, registers 1..512, occupancy 0..1. Never reverse a range.",
        "proposal_may_include": sorted(CONTEXT_FIELDS),
    }
    proposal_schema, _ = compatibilize_schema(schema(task)); validate_proposal_contract(proposal_schema)
    return {"model": config["name"], "messages": [
        {"role": "system", "content": "只输出 Proposal v2 JSON，不输出 Markdown。保持 semantic contract 不变，只改变 execution schedule。expected_schedule_delta 只能包含合法调度字段，安全断言放入 proof_obligations。repair_performance 只能使用 action=repair 或 action=noop。"},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))}],
        "max_tokens": 2048, "temperature": 0.2, "stream": False,
        "chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 384,
        "structured_outputs": {"json": proposal_schema, "disable_any_whitespace": True}}


def validate_generated_proposal(proposal: dict, task: str) -> None:
    spec = TASKS[task]
    allowed = PROPOSAL_FIELDS | CONTEXT_FIELDS
    if not PROPOSAL_FIELDS.issubset(set(proposal)) or not set(proposal).issubset(allowed):
        raise ValueError("generation Proposal v2 top-level fields mismatch")
    if proposal.get("mechanism") not in spec["mechanisms"] or proposal.get("route") != "repair_performance":
        raise ValueError("generation Proposal v2 mechanism/route mismatch")
    if proposal.get("shape_ids") != [spec["shape"]]:
        raise ValueError("generation Proposal v2 shape mismatch")
    prediction = proposal.get("resource_prediction")
    prediction_fields = {"source", "waves", "threads", "LDS", "registers", "occupancy"}
    if not isinstance(prediction, dict) or set(prediction) != prediction_fields:
        raise ValueError("resource_prediction fields are incomplete")
    if prediction.get("source") != "prediction":
        raise ValueError("resource_prediction source is invalid")
    for field in ("waves", "threads", "LDS", "registers", "occupancy"):
        value = prediction.get(field)
        if not isinstance(value, list) or len(value) != 2 or any(type(x) not in (int, float) or x < 0 for x in value) or value[0] > value[1]:
            raise ValueError(f"{field} resource prediction must be a non-negative range")
    edits = proposal.get("edits")
    if not isinstance(edits, list):
        raise ValueError("edits must be an array")
    required_edit = {"file", "unique_anchor", "old_hash", "new_text", "expected_match_count"}
    for edit in edits:
        if set(edit) != required_edit:
            raise ValueError("edit schema requires old_hash and expected_match_count")
        if not isinstance(edit["old_hash"], str) or len(edit["old_hash"]) != 64:
            raise ValueError("edit old_hash must be SHA-256")
        if edit["expected_match_count"] != 1:
            raise ValueError("edit expected_match_count must equal one")
    for field in CONTEXT_FIELDS:
        if field in proposal and (not isinstance(proposal[field], dict) or not proposal[field]):
            raise ValueError(f"{field} context must be a non-empty object when present")


def run(task: str, config_path: Path, out: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))["model"]
    spec = TASKS[task]; request_id = f"repair-probe-{task}-{uuid.uuid4().hex}"
    out.mkdir(parents=True, exist_ok=False)
    body = request_body(config, task, request_id); raw_body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    request_hash = _sha(raw_body); (out / "request.json").write_bytes(raw_body)
    state = {"schema_version": "engineering-repair-probe-v1", "request_id": request_id,
             "parent_id": spec["parent"], "task": task, "attempt": 1,
             "request_sha256": request_hash, "response_sha256": None, "status": "dispatched",
             "failure_class": None, "started_unix": time.time()}
    (out / "request-state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    endpoint = config["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}; req = urllib.request.Request(endpoint, data=raw_body, headers=headers)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=min(900, config.get("timeout_seconds", 900))) as response:
            status = response.status; raw = response.read(2 * 1024 * 1024 + 1)
            header_summary = {"content_type": response.headers.get("Content-Type"), "content_length": response.headers.get("Content-Length"), "server": response.headers.get("Server")}
        response_hash = _sha(raw); (out / "response.json").write_bytes(raw)
        data = json.loads(raw); usage = _usage(data.get("usage"))
        if status != 200 or data.get("model") != config["name"]:
            raise ValueError("generation response status/model mismatch")
        choices = data.get("choices"); content = choices[0].get("message", {}).get("content") if isinstance(choices, list) and len(choices) == 1 else None
        if not isinstance(content, str) or choices[0].get("finish_reason") != "stop":
            raise ValueError("generation response choices schema failure")
        proposal = json.loads(content)
        validate_generated_proposal(proposal, task)
        (out / "proposal.json").write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        state.update(status="parsed", response_sha256=response_hash, model=data.get("model"), usage=usage,
                     response_headers_summary=header_summary, service_seconds=time.monotonic() - started)
        result = {"status": "parsed", "failure_class": None, "proposal": proposal, "usage": usage, "response_sha256": response_hash}
    except urllib.error.HTTPError as exc:
        body = exc.read(2 * 1024 * 1024 + 1) if hasattr(exc, "read") else b""; body_hash = _sha(body) if body else None
        if body: (out / "error-body.bin").write_bytes(body)
        state.update(status="model_service_failure", failure_class="model_service_failure", http_status=getattr(exc, "code", None), error_body_sha256=body_hash, error_body_summary=body.decode(errors="replace")[:500], service_seconds=time.monotonic() - started)
        result = {"status": state["status"], "failure_class": state["failure_class"], "http_status": state.get("http_status"), "error_body_sha256": body_hash}
    except TimeoutError as exc:
        state.update(status="model_service_failure", failure_class="model_service_failure", error_body_summary=str(exc), service_seconds=time.monotonic() - started)
        result = {"status": state["status"], "failure_class": state["failure_class"]}
    except Exception as exc:
        state.update(status="generation_schema_failure", failure_class="generation_schema_failure", error_body_summary=str(exc), service_seconds=time.monotonic() - started)
        result = {"status": state["status"], "failure_class": state["failure_class"], "error": str(exc)}
    state["service_seconds"] = state.get("service_seconds", time.monotonic() - started)
    (out / "request-state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps({"task": task, "request_id": request_id, "parent_id": spec["parent"], "model_requests": 1, **result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("task", choices=sorted(TASKS)); parser.add_argument("--config", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.task, args.config.resolve(), args.out.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
