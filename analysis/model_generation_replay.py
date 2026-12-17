"""Offline generation_response_v1 and Proposal v2 replay; never calls a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.controller_v2 import PROPOSAL_FIELDS, fingerprint, semantic_contract
from agent.model_service_preflight import parse_generation_response
from agent.performance_repair import performance_feedback, validate_repair


def contract(task):
    if task == "layernorm_compat_v1":
        return semantic_contract(task=task, inputs=3, outputs=1, shape_spec={"shape": "L02", "dims": [2048, 4096]},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"}, layout="contiguous", reduction_axis=1,
            math_ops=["mean", "centered_variance", "rsqrt", "affine"], output_writeback="Y[row,col] exactly once")
    return semantic_contract(task=task, inputs=2, outputs=1, shape_spec={"shape": "L02", "dims": [1024, 1024, 1024]},
        dtype={"input": "fp16", "accum": "fp32", "output": "fp16"}, layout="contiguous", reduction_axis="K",
        math_ops=["multiply", "add"], output_writeback="C[m,n] exactly once")


def proposal(mechanism, delta):
    return {"action": "repair", "mechanism": mechanism, "route": "repair_performance", "shape_ids": ["L02"],
        "hardware_evidence_ids": ["bw1000", "pair"],
        "resource_prediction": {"source": "prediction", "waves": [1, 160], "threads": [64, 256],
            "LDS": [0, 65536], "registers": [32, 160], "occupancy": [0.1, 1.0]}, "edits": [],
        "expected_schedule_delta": delta, "proof_obligations": ["semantic contract unchanged", "shape guard"]}


def envelope(p):
    return json.dumps({"model": "Qwen3.8-Flash-Next", "choices": [{"message": {"content": json.dumps(p)}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                                 "completion_tokens_details": {"reasoning_tokens": 1}}}).encode()


def replay(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ln, mm = contract("layernorm_compat_v1"), contract("matmul_v1")
    lnf = performance_feedback(task="layernorm_compat_v1", shape="L02", pci="0000:86:00.0", parent_candidate="g0", candidate="bad",
        parent_median_us=82, candidate_median_us=318, reference_iqr=.01, candidate_iqr=.01, device_graph_diff={"changed": True},
        semantic_contract_fingerprint=fingerprint(ln), execution_schedule_fingerprint="a"*64, hardware_evidence_ids=["bw1000"])
    mmf = performance_feedback(task="matmul_v1", shape="L02", pci="0000:86:00.0", parent_candidate="g0", candidate="bad",
        parent_median_us=155, candidate_median_us=276, reference_iqr=.01, candidate_iqr=.01, device_graph_diff={"changed": True},
        semantic_contract_fingerprint=fingerprint(mm), execution_schedule_fingerprint="b"*64, hardware_evidence_ids=["bw1000"])
    cases = {
        "valid_layernorm_vectorized_load": ("layernorm_compat_v1", ln, lnf, proposal("vectorized_load", {"vectorization": [1, 4]}), {"threads": 256}, {"threads": 256, "vectorization": 4}),
        "valid_matmul_lds_reuse": ("matmul_v1", mm, mmf, proposal("lds_reuse", {"LDS": [4096, 8192], "tile": [64, 64, 32]}), {"threads": 128}, {"threads": 128, "LDS": 8192, "tile": [64, 64, 32]}),
        "invalid_matmul_threads_only": ("matmul_v1", mm, mmf, proposal("mma", {"threads": [128, 256]}), {"threads": 128}, {"threads": 256}),
        "invalid_semantic_change": ("matmul_v1", mm, mmf, proposal("lds_reuse", {"LDS": [4096, 8192]}), {"threads": 128}, {"threads": 128, "LDS": 8192}),
    }
    result = {"kind": "generation_response_v1-replay", "model_requests": 0, "device_runs": 0, "cases": {}}
    for name, (task, sem, fb, prop, parent_schedule, candidate_schedule) in cases.items():
        raw = envelope(prop)
        (out / (name + ".response.json")).write_bytes(raw)
        try:
            parsed = parse_generation_response(raw, expected_model="Qwen3.8-Flash-Next", proposal_fields=PROPOSAL_FIELDS)
            checked = validate_repair(parsed["proposal"], task=task, shape="L02", hardware_evidence_ids={"bw1000", "pair"},
                parent_semantic=sem, candidate_semantic=(dict(sem, reduction_axis="M") if name == "invalid_semantic_change" else sem),
                parent_schedule=parent_schedule, candidate_schedule=candidate_schedule,
                historical_fingerprints=set(), performance=fb)
            result["cases"][name] = {"passed": name.startswith("valid_"), "controller": checked}
        except Exception as exc:
            result["cases"][name] = {"passed": not name.startswith("valid_"), "failure_class": "model_rejected", "error": str(exc)}
    result["passed"] = all(v["passed"] for v in result["cases"].values())
    (out / "replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True); args = p.parse_args()
    print(json.dumps(replay(args.out.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
