"""No-device replay for performance_feedback v1 and repair_performance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.controller_v2 import execution_schedule, fingerprint, semantic_contract
from agent.performance_repair import (gate, performance_feedback,
                                      repair_prompt_context, validate_repair)


def contracts():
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
    return ln, mm


def proposal(task, mechanism, delta, action="repair"):
    return {"action": action, "mechanism": mechanism, "route": "repair_performance",
        "shape_ids": ["L02"], "hardware_evidence_ids": ["bw1000", "g0-pair"],
        "resource_prediction": {"source": "prediction", "waves": [1, 160],
            "threads": [64, 256], "LDS": [0, 65536], "registers": [32, 160],
            "occupancy": [0.1, 1.0]}, "edits": [],
        "expected_schedule_delta": delta,
        "proof_obligations": ["semantic contract unchanged", "shape guard", "full correctness"]}


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ln, mm = contracts()
    lnf = performance_feedback(task="layernorm_compat_v1", shape="L02", pci="0000:86:00.0",
        parent_candidate="1673d953b0874dbee2db3a191e9e24585fc03cecc5e4d4bd169b55c14e1d67ec",
        candidate="a8ed2d4482f080e7fb581c7af26c43024278508f8887e94c562fdc3364a0b744",
        parent_median_us=82.87384, candidate_median_us=318.884,
        reference_iqr=.00198856, candidate_iqr=.00060959,
        device_graph_diff={"changed_shapes": ["L02"], "candidate_graphs": "38df..."},
        semantic_contract_fingerprint=fingerprint(ln), execution_schedule_fingerprint="4c"*32,
        hardware_evidence_ids=["bw1000-snapshot", "g0-pair"], F_median_us=32.3571,
        pytorch_median_us=255.39874, parent_source_hash="afd7...", candidate_source_hash="fd2194...")
    mmf = performance_feedback(task="matmul_v1", shape="L02", pci="0000:86:00.0",
        parent_candidate="1deb69c49fb4d41a8456f1ebbd2c1c8130f60e246c96abd49b03f45b14c7075d",
        candidate="b849cdcda256c6cd39000708bbd910b9c3eb50bbe98c0e5277129e1dda50bc50",
        parent_median_us=155.22348, candidate_median_us=276.1321,
        reference_iqr=.00085361, candidate_iqr=.00179439,
        device_graph_diff={"changed_shapes": ["L02"], "candidate_graphs": "01ae..."},
        semantic_contract_fingerprint=fingerprint(mm), execution_schedule_fingerprint="37"*32,
        hardware_evidence_ids=["bw1000-snapshot", "g0-pair"], F_median_us=53.30426,
        pytorch_median_us=85.81396, parent_source_hash="ba143...", candidate_source_hash="9149d9...")
    records = []
    results = {}
    def attempt(name, fn):
        try:
            results[name] = {"passed": True, "detail": fn()}
        except Exception as exc:
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    attempt("layernorm_feedback_object", lambda: lnf)
    attempt("matmul_feedback_object", lambda: mmf)
    attempt("layernorm_valid_vectorized_repair", lambda: validate_repair(
        proposal("layernorm_compat_v1", "vectorized_load", {"vectorization": [1, 4], "lds": [0, 16384]}),
        task="layernorm_compat_v1", shape="L02", hardware_evidence_ids={"bw1000", "g0-pair"},
        parent_semantic=ln, candidate_semantic=ln, parent_schedule={"threads": 256},
        candidate_schedule={"threads": 256, "vectorization": 4, "lds": 16384},
        historical_fingerprints=set(), performance=lnf))
    attempt("matmul_valid_lds_repair", lambda: validate_repair(
        proposal("matmul_v1", "lds_reuse", {"LDS": [4096, 8192], "tile": [64, 64, 32], "pipeline": [1, 2]}),
        task="matmul_v1", shape="L02", hardware_evidence_ids={"bw1000", "g0-pair"},
        parent_semantic=mm, candidate_semantic=mm, parent_schedule={"threads": 128},
        candidate_schedule={"threads": 128, "LDS": 8192, "tile": [64, 64, 32], "pipeline": 2},
        historical_fingerprints=set(), performance=mmf))
    attempt("same_schedule_rejected", lambda: _reject(lambda: validate_repair(
        proposal("matmul_v1", "lds_reuse", {"LDS": [4096, 8192]}), task="matmul_v1", shape="L02",
        hardware_evidence_ids={"bw1000", "g0-pair"}, parent_semantic=mm, candidate_semantic=mm,
        parent_schedule={"threads": 128}, candidate_schedule={"threads": 128, "LDS": 8192},
        historical_fingerprints={fingerprint({"threads": 128, "LDS": 8192})}, performance=mmf)))
    attempt("layernorm_parameter_only_rejected", lambda: _reject(lambda: validate_repair(
        proposal("layernorm_compat_v1", "vectorized_load", {"threads": [128, 256]}), task="layernorm_compat_v1", shape="L02",
        hardware_evidence_ids={"bw1000", "g0-pair"}, parent_semantic=ln, candidate_semantic=ln,
        parent_schedule={"threads": 128}, candidate_schedule={"threads": 256},
        historical_fingerprints=set(), performance=lnf)))
    attempt("matmul_threads_only_rejected", lambda: _reject(lambda: validate_repair(
        proposal("matmul_v1", "mma", {"threads": [128, 256]}), task="matmul_v1", shape="L02",
        hardware_evidence_ids={"bw1000", "g0-pair"}, parent_semantic=mm, candidate_semantic=mm,
        parent_schedule={"threads": 128}, candidate_schedule={"threads": 256},
        historical_fingerprints=set(), performance=mmf)))
    attempt("semantic_change_rejected", lambda: _reject(lambda: validate_repair(
        proposal("matmul_v1", "lds_reuse", {"LDS": [4096, 8192]}), task="matmul_v1", shape="L02",
        hardware_evidence_ids={"bw1000", "g0-pair"}, parent_semantic=mm,
        candidate_semantic=dict(mm, reduction_axis="M"), parent_schedule={"threads": 128},
        candidate_schedule={"threads": 128, "LDS": 8192}, historical_fingerprints=set(), performance=mmf)))
    for feedback in (lnf, mmf):
        results[feedback["task"]+"_gate"] = gate(feedback["speedup"], feedback["reference_iqr"], feedback["candidate_iqr"])
        results[feedback["task"]+"_prompt"] = repair_prompt_context(
            feedback=feedback, parent_semantic=ln if feedback["task"].startswith("layer") else mm,
            parent_schedule={"threads": 128}, hardware={"wave": 64, "cu": 80, "lds_limit": 65536},
            mechanism_history=["row_cache" if feedback["task"].startswith("layer") else "mma"],
            current_best_f={"median_us": feedback["F_median_us"]},
            pytorch_reference={"median_us": feedback["pytorch_median_us"]}, editable_anchors=[],
            operator_skill="hardware feedback repair")
    result = {"kind": "controller-v2-performance-repair-offline",
              "passed": all(v.get("passed", True) for k, v in results.items()
                             if not (k.endswith("_gate") or k.endswith("_prompt"))),
              "model_requests": 0, "device_runs": 0, "full_experiment_started": False,
              "formal_performance_eligible": False, "results": results}
    (out / "offline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fixtures = out / "fixtures"
    fixtures.mkdir(exist_ok=True)
    fixture_values = {
        "response-layernorm-vectorized_load.json": proposal(
            "layernorm_compat_v1", "vectorized_load", {"vectorization": [1, 4], "lds": [0, 16384]}),
        "response-matmul-lds_reuse.json": proposal(
            "matmul_v1", "lds_reuse", {"LDS": [4096, 8192], "tile": [64, 64, 32], "pipeline": [1, 2]}),
        "response-invalid-threads-only.json": proposal(
            "matmul_v1", "mma", {"threads": [128, 256]}),
        "response-invalid-semantic-change.json": proposal(
            "matmul_v1", "lds_reuse", {"LDS": [4096, 8192]}),
    }
    for name, value in fixture_values.items():
        (fixtures / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _reject(fn):
    try:
        fn()
    except ValueError as exc:
        return {"rejected": str(exc)}
    raise AssertionError("invalid repair was accepted")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(p.parse_args().out.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
