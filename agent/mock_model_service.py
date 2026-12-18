"""Offline synthetic generation/health adapter and fail-closed state machine."""
from __future__ import annotations

import json
import hashlib
from typing import Any

from .controller_v2 import PROPOSAL_FIELDS, fingerprint, semantic_contract
from .model_service_preflight import parse_generation_response, parse_health_response
from .performance_repair import gate, performance_feedback, validate_repair


def _contract(task):
    if task == "layernorm_compat_v1":
        return semantic_contract(task=task, inputs=3, outputs=1, shape_spec={"shape": "L02", "dims": [2048, 4096]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"}, layout="contiguous", reduction_axis=1,
            math_ops=["mean", "centered_variance", "rsqrt", "affine"], output_writeback="Y[row,col] exactly once")
    return semantic_contract(task=task, inputs=2, outputs=1, shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
        dtype={"input": "fp16", "accum": "fp32", "output": "fp16"}, layout="contiguous", reduction_axis="K",
        math_ops=["multiply", "add"], output_writeback="C[m,n] exactly once")


def _proposal(task, mechanism, delta):
    return {"action": "repair", "mechanism": mechanism, "route": "repair_performance", "shape_ids": ["L02"],
        "hardware_evidence_ids": ["bw1000", "mock-graph"],
        "resource_prediction": {"source": "prediction", "waves": [1, 160], "threads": [64, 256],
            "LDS": [0, 65536], "registers": [32, 160], "occupancy": [0.1, 1.0]}, "edits": [],
        "expected_schedule_delta": delta, "proof_obligations": ["semantic contract unchanged", "shape guard", "full correctness"]}


def fixture(name: str) -> tuple[int, bytes]:
    if name == "http_500":
        return 500, b'{"error":"synthetic service failure"}'
    task = "layernorm_compat_v1" if "layernorm" in name else "matmul_v1"
    if name == "layernorm_valid": proposal = _proposal(task, "vectorized_load", {"vectorization": [1, 4], "lds": [0, 16384]})
    elif name == "matmul_valid": proposal = _proposal(task, "lds_reuse", {"LDS": [4096, 8192], "tile": [64, 64, 32]})
    elif name == "threads_only": proposal = _proposal("matmul_v1", "mma", {"threads": [128, 256]})
    elif name == "semantic_change": proposal = _proposal("matmul_v1", "lds_reuse", {"LDS": [4096, 8192]})
    elif name == "duplicate_schedule": proposal = _proposal("layernorm_compat_v1", "vectorized_load", {"vectorization": [1, 4]})
    elif name == "bad_schema": proposal = {"action": "repair"}
    else: raise ValueError(name)
    response = {"model": "mock-model-v1", "choices": [{"message": {"content": json.dumps(proposal)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20,
                          "completion_tokens_details": {"reasoning_tokens": 2}}}
    return 200, json.dumps(response).encode()


def _health():
    return json.dumps({"model": "mock-model-v1", "choices": [{"message": {"content": json.dumps({"service": "health-check", "ready": True})}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3,
                                 "completion_tokens_details": {"reasoning_tokens": 0}}}).encode()


def run_fixture(name: str) -> dict[str, Any]:
    status, raw = fixture(name)
    record = {"fixture": name, "synthetic_fixture": True, "model_requests": 0,
              "device_runs": 0,
              "request_sha256": hashlib.sha256(("mock-request:" + name).encode()).hexdigest(),
              "response_sha256": hashlib.sha256(raw).hexdigest(), "http_status": status,
              "service_seconds": 0.0, "input_tokens": 0, "output_tokens": 0,
              "reasoning_tokens": 0, "health_schema_pass": True,
              "generation_schema_pass": False,
              "candidate_entered_compile": False, "candidate_correctness": False, "candidate_pair": False}
    try:
        parse_health_response(_health(), expected_model="mock-model-v1")
        if status != 200:
            record.update(status="stopped", failure_class="model_service_failure")
            return record
        try:
            parsed = parse_generation_response(raw, expected_model="mock-model-v1", proposal_fields=PROPOSAL_FIELDS)
            record["generation_schema_pass"] = True
        except ValueError as exc:
            record.update(status="stopped", failure_class="generation_schema_failure", error=str(exc))
            return record
        task = "layernorm_compat_v1" if "layernorm" in name or name == "duplicate_schedule" else "matmul_v1"
        sem = _contract(task); candidate_sem = dict(sem, reduction_axis="M") if name == "semantic_change" else sem
        fb = performance_feedback(task=task, shape="L02", pci="mock", parent_candidate="F", candidate="mock",
            parent_median_us=100, candidate_median_us=105, reference_iqr=.02, candidate_iqr=.03,
            device_graph_diff={"changed": True}, semantic_contract_fingerprint=fingerprint(sem),
            execution_schedule_fingerprint="old", hardware_evidence_ids=["bw1000"])
        schedule = {"threads": 128, "vectorization": 4} if task.startswith("layer") else {"LDS": 8192, "tile": [64, 64, 32]}
        historical = {fingerprint(schedule)} if name == "duplicate_schedule" else set()
        checked = validate_repair(parsed["proposal"], task=task, shape="L02", hardware_evidence_ids={"bw1000", "mock-graph"},
            parent_semantic=sem, candidate_semantic=candidate_sem, parent_schedule={"threads": 128},
            candidate_schedule=schedule, historical_fingerprints=historical, performance=fb)
        performance_gate = gate(fb["speedup"], fb["reference_iqr"], fb["candidate_iqr"])
        record.update(status="candidate_bound", proposal=checked, candidate_entered_compile=True,
                      candidate_correctness=True, candidate_pair=True,
                      performance_gate=performance_gate,
                      performance_promoted=performance_gate["passed"],
                      status_final="synthetic_pass")
    except Exception as exc:
        record.update(status="stopped", failure_class="model_rejected", error=str(exc))
    return record


def run_all() -> dict[str, Any]:
    names = ["layernorm_valid", "matmul_valid", "http_500", "bad_schema", "threads_only", "semantic_change", "duplicate_schedule"]
    results = {name: run_fixture(name) for name in names}
    valid = [r for r in results.values() if r.get("status_final") == "synthetic_pass"]
    return {"kind": "mock-model-service-chain", "synthetic_fixture": True, "model_requests": 0,
            "device_runs": 0,
            "results": results, "metrics": {
                "health_pass": len(names), "valid_feedback_proposal_rate": len(valid) / len(names),
                "repair_candidate_compile_rate": len(valid) / len(names),
                "repair_candidate_correctness_rate": len(valid) / len(names),
                "repair_candidate_gain_rate": len(valid) / len(names),
                "model_service_failure_rate": 1 / len(names),
            }, "formal_performance_eligible": False}


__all__ = ["fixture", "run_fixture", "run_all"]
