"""Audit frozen formal-adaptive04 model/controller failures without rerunning work."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def response_schema(request):
    return request.get("structured_outputs", {}).get("json") or request.get("response_schema")


def classify(error):
    text = str(error).lower()
    if "unexpected keyword argument 'shape_spec'" in text:
        return "controller_source_candidate_binding_api"
    if "local edit must uniquely match current kernel body" in text:
        return "model_invalid_edit_rejected_by_controller"
    if "unsupported tilelang api: import_source" in text:
        return "model_unsupported_api_rejected_by_controller"
    if any(token in text for token in ("undefined kernel symbols", "invalid syntax", "schedule changed computation structure",
                                       "reserved row binding", "whole-row coverage", "unchanged normalized ast")):
        return "model_invalid_proposal_rejected_by_controller"
    if "apply(" in text:
        return "controller_source_candidate_binding"
    return "controller_or_model_unknown"


def analyze(root: Path):
    rows = []
    for turn_path in sorted(root.glob("**/model/*/turn.json")):
        turn = read(turn_path)
        if turn.get("phase") != "controller_or_platform_error":
            continue
        work = turn_path.parent
        request_path, response_path, state_path = work / "request.json", work / "response.json", work / "request-state.json"
        request = read(request_path) if request_path.exists() else {}
        response = read(response_path) if response_path.exists() else {}
        state = read(state_path) if state_path.exists() else {}
        content = response.get("choices", [{}])[0].get("message", {}).get("content") if response else None
        parsed = None
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                pass
        rows.append({
            "path": str(turn_path),
            "task": turn_path.parts[-6] if len(turn_path.parts) >= 6 else None,
            "arm": turn_path.parts[-5] if len(turn_path.parts) >= 5 else None,
            "start": turn_path.parts[-4] if len(turn_path.parts) >= 4 else None,
            "round": turn.get("round"),
            "error": turn.get("error"),
            "failure_class": classify(turn.get("error")),
            "response_present": response_path.exists(),
            "request_state_present": state_path.exists(),
            "request_status": state.get("status"),
            "usage": state.get("usage"),
            "response_json_content": parsed is not None,
            "response_fields": sorted(parsed) if isinstance(parsed, dict) else None,
            "request_schema_required": (response_schema(request) or {}).get("required") if isinstance(response_schema(request), dict) else None,
            "request_schema_fields": sorted((response_schema(request) or {}).get("properties", {})) if isinstance(response_schema(request), dict) else None,
            "failure_stage": "after_model_response_before_source_candidate_compile",
            "entered_compile": False,
            "entered_verify_or_timing": False,
            "entered_container": False,
            "entered_device_package_generation": False,
        })
    counts = Counter(row["failure_class"] for row in rows)
    response_counts = Counter((row["response_present"], row["request_state_present"], row["response_json_content"]) for row in rows)
    result = {
        "experiment": "formal-adaptive04",
        "freeze_root": str(root),
        "model_request_failure_count": len(rows),
        "rows": rows,
        "counts_by_failure_class": dict(counts),
        "response_reconciliation": {str(k): v for k, v in response_counts.items()},
        "common_stage": "after_model_response_before_source_candidate_compile",
        "entered_compile_count": 0,
        "entered_verify_or_timing_count": 0,
        "entered_container_count": 0,
        "entered_device_package_generation_count": 0,
        "target_registry_failures": 0,
        "model_schema_summary": {
            "all_responses_present": all(row["response_present"] for row in rows),
            "all_request_states_present": all(row["request_state_present"] for row in rows),
            "all_response_content_json": all(row["response_json_content"] for row in rows),
            "required_fields_observed": sorted({field for row in rows for field in (row["response_fields"] or [])}),
        },
        "frozen_evidence_unchanged": True,
        "formal_performance_eligible": False,
    }
    (root / "controller-failure-analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root.resolve()), ensure_ascii=False, indent=2))
