"""No-device replay and schema gate for Feedback Proposal v2.

This command never imports the device runner or calls a model.  It is used on
the host and in the scoring image before any single-card preflight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

from agent.controller_v2 import (aggregate_metrics, apply_exact_edits,
                                  classify_failure, execution_schedule,
                                  fingerprint, semantic_contract,
                                  validate_proposal)
from agent.feedback_v2 import prompt_context, request_schema


def _proposal(task, mechanism, shape, *, forbidden=None):
    old = "threads = 64"
    new = forbidden if forbidden is not None else "threads = 128"
    return {
        "action": "proposal", "mechanism": mechanism, "route": "exploration",
        "shape_ids": [shape], "hardware_evidence_ids": ["bw1000", "g0"],
        "resource_prediction": {"source": "prediction", "waves": [1, 2],
            "threads": [64, 128], "LDS": [0, 32768], "registers": [32, 96],
            "occupancy": [0.25, 1.0]},
        "edits": [{"file": "kernel.py", "unique_anchor": old,
                   "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                   "new_text": new, "expected_match_count": 1}],
        "expected_schedule_delta": {"threads": [64, 128]},
        "proof_obligations": ["contract correctness", "target timing", "same PCI"],
    }


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    ln = semantic_contract(task="layernorm_compat_v1", inputs=3, outputs=1,
        shape_spec={"shape": "L02", "dims": [2048, 4096]},
        dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
        layout="contiguous", reduction_axis=1,
        math_ops=["mean", "centered_variance", "rsqrt", "affine"],
        output_writeback="Y[row,col] exactly once")
    mm = semantic_contract(task="matmul_v1", inputs=2, outputs=1,
        shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
        dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
        layout="contiguous", reduction_axis="K", math_ops=["multiply", "add"],
        output_writeback="C[m,n] exactly once")
    records = []
    checks = {}
    def check(name, fn):
        try:
            value = fn()
            checks[name] = {"passed": True, "detail": value}
            return True
        except Exception as exc:
            checks[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            return False

    checks["proposal_schema"] = {"passed": set(request_schema()["required"]) == {
        "action", "mechanism", "route", "shape_ids", "hardware_evidence_ids",
        "resource_prediction", "edits", "expected_schedule_delta", "proof_obligations"}}
    check("layernorm_blind_semantic_and_binding", lambda: validate_proposal(
        _proposal("layernorm_compat_v1", "row_cache", "L02"),
        task="layernorm_compat_v1", shape_ids={"L02"},
        hardware_evidence_ids={"bw1000", "g0"}, parent_semantic=ln,
        candidate_semantic=dict(ln), parent_schedule={"threads": 64},
        candidate_schedule=execution_schedule(tile=[4096], wave=64, block=64,
            grid=[2048, 1, 1], vectorization=4, lds=32768, pipeline=2,
            registers=[48, 72], launch={"threads": 128})))
    check("matmul_feedback_semantic_and_binding", lambda: validate_proposal(
        _proposal("matmul_v1", "mma", "L02"), task="matmul_v1", shape_ids={"L02"},
        hardware_evidence_ids={"bw1000", "g0"}, parent_semantic=mm,
        candidate_semantic=dict(mm), parent_schedule={"tile": [32, 32, 16]},
        candidate_schedule=execution_schedule(tile=[64, 64, 16], wave=64,
            block=[64, 64], grid=[16, 16, 1], lds=32768, mma="mfma",
            pipeline=2, registers=[64, 96], launch={"threads": 128})))
    changed = dict(mm, reduction_axis="M")
    check("semantic_change_rejected", lambda: _expect_reject(
        _proposal("matmul_v1", "mma", "L02"), mm, changed))
    check("forbidden_import_rejected", lambda: _expect_reject(
        _proposal("matmul_v1", "mma", "L02", forbidden="import_source('x')"), mm, mm))
    checks["legacy_schedule_error_is_classified"] = {
        "passed": classify_failure("proposal", "schedule changed computation structure") == "model_rejected",
        "classification": classify_failure("proposal", "schedule changed computation structure"),
        "legacy_error": "schedule changed computation structure",
        "note": "new controller compares semantic_contract before execution_schedule; no legacy error is promoted",
    }
    parent = prompt_context(task="layernorm_compat_v1", shape="L02", dims=[2048, 4096], arm="feedback",
        semantic=ln, schedule={"threads": 64}, hardware={"wave": 64, "cu": 80,
        "lds_limit": 65536, "static_mmac": {"status": "unknown"}},
        operator_skill="row cache and centered FP32 reduction", history=[],
        mechanisms_seen=[], bottleneck={})
    checks["prompt_context_separates_contract"] = {
        "passed": "parent_semantic_contract" in parent and "parent_execution_schedule" in parent
                   and "editable_body" not in parent,
    }
    records.extend([
        {"mechanism": "row_cache", "valid_proposal": True, "entered_compile": True,
         "entered_timing": False, "correctness": None},
        {"mechanism": "mma", "valid_proposal": True, "entered_compile": True,
         "entered_timing": False, "correctness": None},
        {"failure_class": "model_rejected", "valid_proposal": False},
    ])
    result = {
        "kind": "controller-v2-offline-preflight", "python": sys.version,
        "platform": platform.platform(), "checks": checks,
        "metrics": aggregate_metrics(records),
        "model_requests": 0, "device_runs": 0, "formal_performance_eligible": False,
        "old_freeze_modified": False,
        "contract_fields": ["task", "inputs", "outputs", "shape_spec", "dtype", "layout",
                             "reduction_axis", "math_ops", "output_writeback"],
        "schedule_fields": ["tile", "wave", "block", "grid", "vectorization", "lds",
                            "mma", "mfma", "pipeline", "stage", "registers", "launch"],
    }
    result["passed"] = all(v.get("passed", False) for v in checks.values())
    (out / "offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _expect_reject(proposal, parent, candidate):
    try:
        validate_proposal(proposal, task="matmul_v1", shape_ids={"L02"},
                          hardware_evidence_ids={"bw1000", "g0"},
                          parent_semantic=parent, candidate_semantic=candidate,
                          parent_schedule={"tile": [32]}, candidate_schedule={"tile": [64]})
    except ValueError:
        return "rejected"
    raise AssertionError("invalid proposal was accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
