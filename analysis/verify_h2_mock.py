"""Machine-check the H2 synthetic fixture contract and fail-closed gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def verify(summary_path: Path, gate_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    expected = {
        "http_500": "model_service_failure",
        "bad_schema": "generation_schema_failure",
        "threads_only": "model_rejected",
        "semantic_change": "model_rejected",
        "duplicate_schedule": "model_rejected",
    }
    assert summary["synthetic_fixture"] is True
    assert summary["model_requests"] == 0
    assert summary["device_runs"] == 0
    assert summary["formal_performance_eligible"] is False
    for name, result in summary["results"].items():
        assert result["synthetic_fixture"] is True, name
        assert result["model_requests"] == 0, name
        assert result["device_runs"] == 0, name
    for name in ("layernorm_valid", "matmul_valid"):
        result = summary["results"][name]
        assert result["generation_schema_pass"] is True
        assert result["candidate_entered_compile"] is True
        assert result["candidate_correctness"] is True
        assert result["candidate_pair"] is True
        assert result["performance_gate"]["speedup"] < 1.0
        assert result["performance_gate"]["passed"] is False
        assert result["performance_promoted"] is False
    for name, failure in expected.items():
        result = summary["results"][name]
        assert result["failure_class"] == failure, (name, result)
        assert result["candidate_entered_compile"] is False
    assert gate["model_health_pass"] is True
    assert gate["generation_schema_pass"] is True
    assert gate["endpoint_available"] is False
    assert gate["real_repair_allowed"] is False
    assert gate["new_real_repair_requests"] == 0
    return {
        "passed": True,
        "fixtures": len(summary["results"]),
        "model_requests": summary["model_requests"],
        "device_runs": summary["device_runs"],
        "formal_performance_eligible": summary["formal_performance_eligible"],
        "real_repair_allowed": gate["real_repair_allowed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.summary, args.gate), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
