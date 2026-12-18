"""Run one fail-closed, read-only model service health/schema probe."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from agent.generation import read
from agent.model_service_preflight import (error_summary, metrics, parse_response,
                                            request_body, request_identity, token_fields)


def run(config: Path, out: Path):
    cfg = read(config)["model"]
    out.mkdir(parents=True, exist_ok=False)
    endpoint_url = cfg["base_url"].rstrip("/") + "/chat/completions"
    endpoint_url_sha256 = hashlib.sha256(endpoint_url.encode()).hexdigest()
    body = request_body(cfg["name"])
    raw_body = json.dumps(body, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode()
    (out / "request.json").write_bytes(raw_body)
    identity = request_identity(body)
    state = {"schema_version": 1, "endpoint_role": "health", "endpoint_url": endpoint_url,
             "endpoint_url_sha256": endpoint_url_sha256, "status": "dispatched",
             **identity, "response_sha256": None, "http_status": None,
             "model": cfg["name"], "started": time.time()}
    state["request_time"] = state["started"]
    headers = {"Content-Type": "application/json"}
    import os
    if os.environ.get("HLK_MODEL_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["HLK_MODEL_API_KEY"]
    req = urllib.request.Request(endpoint_url,
                                 data=raw_body, headers=headers)
    record = {"endpoint_role": "health", "endpoint_url": endpoint_url,
              "endpoint_url_sha256": endpoint_url_sha256,
              "health_pass": False, "response_schema_pass": False,
              "failure_class": "model_service_failure", "input_tokens": None,
              "output_tokens": 0, "reasoning_tokens": 0, "service_seconds": None,
              "request_sha256": identity["request_sha256"], "response_sha256": None,
              "raw_response_sha256": None, "error_body_sha256": None,
              "response_headers_summary": None, "http_status": None, "model": cfg["name"]}
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=min(60, cfg.get("timeout_seconds", 60))) as response:
            status = response.status
            raw = response.read(2 * 1024 * 1024 + 1)
        record["http_status"] = status
        record["response_sha256"] = hashlib.sha256(raw).hexdigest()
        record["raw_response_sha256"] = record["response_sha256"]
        record["response_headers_summary"] = {
            "content_type": response.headers.get("Content-Type"),
            "content_length": response.headers.get("Content-Length"),
            "server": response.headers.get("Server"),
        }
        (out / "response.json").write_bytes(raw)
        parsed = parse_response(raw, expected_model=cfg["name"], http_status=status)
        record.update(health_pass=True, response_schema_pass=True, failure_class=None,
                      input_tokens=parsed["tokens"]["input_tokens"],
                      output_tokens=parsed["tokens"]["output_tokens"],
                      reasoning_tokens=parsed["tokens"]["reasoning_tokens"],
                      total_tokens=parsed["tokens"]["total_tokens"],
                      response_id=parsed.get("response_id"))
        state["status"] = "health_pass"
    except urllib.error.HTTPError as exc:
        body_error = exc.read(4096) if hasattr(exc, "read") else b""
        record.update(http_status=getattr(exc, "code", None),
                      error_body_summary=error_summary(exc, body_error),
                      error_body_sha256=hashlib.sha256(body_error).hexdigest() if body_error else None,
                      response_headers_summary={
                          "content_type": getattr(exc, "headers", {}).get("Content-Type") if getattr(exc, "headers", None) else None,
                          "content_length": getattr(exc, "headers", {}).get("Content-Length") if getattr(exc, "headers", None) else None,
                          "server": getattr(exc, "headers", {}).get("Server") if getattr(exc, "headers", None) else None,
                      })
        state.update(status="model_service_failure", http_status=getattr(exc, "code", None),
                     error_body_summary=record["error_body_summary"])
    except ValueError as exc:
        try:
            payload = json.loads(raw)
            usage = token_fields(payload.get("usage"))
            record.update(input_tokens=usage["input_tokens"],
                          output_tokens=usage["output_tokens"],
                          reasoning_tokens=usage["reasoning_tokens"],
                          total_tokens=usage["total_tokens"])
        except Exception:
            pass
        record.update(failure_class="response_schema_failure", error_body_summary=error_summary(exc),
                      error_body_sha256=hashlib.sha256(raw).hexdigest() if "raw" in locals() else None)
        state.update(status="response_schema_failure", error_type=type(exc).__name__,
                     error_body_summary=record["error_body_summary"])
    except Exception as exc:
        record.update(error_body_summary=error_summary(exc))
        state.update(status="model_service_failure", error_type=type(exc).__name__,
                     error_body_summary=record["error_body_summary"])
    record["service_seconds"] = time.monotonic() - started
    state["service_seconds"] = record["service_seconds"]
    state["raw_response_sha256"] = record.get("raw_response_sha256")
    state["error_body_sha256"] = record.get("error_body_sha256")
    state["response_headers_summary"] = record.get("response_headers_summary")
    (out / "request-state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {"kind": "model-service-preflight", "schema_version": "health_response_v1",
              "endpoint_role": "health", "endpoint_url": endpoint_url,
              "endpoint_url_sha256": endpoint_url_sha256,
              "passed": bool(record["health_pass"] and record["response_schema_pass"]),
              "fail_closed": not bool(record["health_pass"] and record["response_schema_pass"]),
              "model_requests": 1, "record": record, "metrics": metrics([record]),
              "formal_repair_allowed": bool(record["health_pass"] and record["response_schema_pass"])}
    (out / "health.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(); run(args.config.resolve(), args.out.resolve())


if __name__ == "__main__": main()
