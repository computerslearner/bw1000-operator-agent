"""Summarize historical, synthetic, device and formal evidence without merging them."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def report(root: Path) -> dict[str, Any]:
    all_v2 = root / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2"
    formal = _read(all_v2 / "formal-adaptive04/freeze-20261218-01/cost-summary.json", {})
    retry = _read(all_v2 / "controller-v2-performance-repair/retry-01/server-summary.json", {})
    gate = _read(all_v2 / "controller-v2-performance-repair/retry-02-gate/retry-02-gate.json", {})
    mock = _read(all_v2 / "controller-v2-model-service/mock-01/mock-summary-v2.json", {})
    health = _read(all_v2 / "controller-v2-model-service/health-20261218-01/health-v1-reinterpreted.json", {})
    stage2 = _read(all_v2 / "controller-v2-engineering-closure/stage2-offline.json", {})
    formal_csv = all_v2 / "formal-adaptive04/freeze-20261218-01/summary.csv"
    formal_rows = []
    if formal_csv.is_file():
        with formal_csv.open(encoding="utf-8", newline="") as stream:
            formal_rows = list(csv.DictReader(stream))
    records = {
        "formal_performance_eligible": {
            "evidence_class": "formal_performance_eligible",
            "model_requests": formal.get("model", {}).get("requests"),
            "input_tokens": formal.get("model", {}).get("prompt_tokens"),
            "output_tokens": formal.get("model", {}).get("completion_tokens"),
            "thinking_tokens": formal.get("model", {}).get("reasoning_tokens"),
            "service_seconds": formal.get("model", {}).get("service_seconds"),
            "gpu_runs": sum(int(row.get("starts", 0)) for row in formal_rows) if formal_rows else None,
            "compile_count": None, "correctness_count": len(formal_rows),
            "performance_pairs": sum(int(row.get("pair_gain", 0)) + int(row.get("pair_flat", 0)) for row in formal_rows) if formal_rows else None,
        },
        "historical": {
            "evidence_class": "historical", "model_requests": retry.get("model_requests", 0),
            "input_tokens": None, "output_tokens": 0, "thinking_tokens": None,
            "service_seconds": sum((x.get("service_seconds") or 0) for x in retry.get("results", [])),
            "gpu_runs": 0, "compile_count": 0, "correctness_count": 0, "performance_pairs": 0,
        },
        "G_health_and_generation_replay": {
            "evidence_class": "historical", "model_requests": 1 if health.get("response", {}).get("tokens") is not None else 0,
            "input_tokens": health.get("response", {}).get("tokens", {}).get("input_tokens"),
            "output_tokens": health.get("response", {}).get("tokens", {}).get("output_tokens"),
            "thinking_tokens": health.get("response", {}).get("tokens", {}).get("reasoning_tokens"),
            "service_seconds": None, "gpu_runs": 0, "compile_count": 0,
            "correctness_count": 0, "performance_pairs": 0,
            "generation_replay_requests": 0,
        },
        "H2_mock": {
            "evidence_class": "synthetic_fixture", "model_requests": mock.get("model_requests", 0),
            "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "service_seconds": 0.0,
            "gpu_runs": mock.get("device_runs", 0), "compile_count": sum(bool(v.get("candidate_entered_compile")) for v in mock.get("results", {}).values()),
            "correctness_count": sum(bool(v.get("candidate_correctness")) for v in mock.get("results", {}).values()),
            "performance_pairs": sum(bool(v.get("candidate_pair")) for v in mock.get("results", {}).values()),
        },
        "stage2_offline": {
            "evidence_class": "historical", "model_requests": 0, "input_tokens": 0,
            "output_tokens": 0, "thinking_tokens": 0, "service_seconds": 0.0,
            "gpu_runs": 0, "compile_count": 0, "correctness_count": 0, "performance_pairs": 0,
        },
        "synthetic_fixture": {
            "evidence_class": "synthetic_fixture", "model_requests": mock.get("model_requests", 0),
            "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "service_seconds": 0.0,
            "gpu_runs": mock.get("device_runs", 0), "compile_count": sum(bool(v.get("candidate_entered_compile")) for v in mock.get("results", {}).values()),
            "correctness_count": sum(bool(v.get("candidate_correctness")) for v in mock.get("results", {}).values()),
            "performance_pairs": sum(bool(v.get("candidate_pair")) for v in mock.get("results", {}).values()),
        },
        "real_device": {
            "evidence_class": "real_device", "model_requests": 0, "input_tokens": 0,
            "output_tokens": 0, "thinking_tokens": 0, "service_seconds": 0.0,
            "gpu_runs": 0, "compile_count": 0, "correctness_count": 0, "performance_pairs": 0,
        },
    }
    return {
        "schema_version": "recovery-cost-report-v1", "records": records,
        "stage2_offline": stage2,
        "blockers": [
            {"id": "generation-http-500", "status": "blocked", "evidence": "retry-01/server-summary.json"},
            {"id": "no-mentor-holdout", "status": "blocked", "detail": "formal_performance_eligible=false; no independent mentor sealed set"},
            {"id": "feedback-regression", "status": "blocked", "detail": "LayerNorm/MatMul Feedback candidates were stable regressions"},
            {"id": "no-real-repair-candidate", "status": "blocked", "detail": "no generation_response_v1 success receipt; no candidate compile/timing"},
        ],
        "claims": {"multi_round_gain_supported": False, "hardware_aware_model_gain_supported": False,
                   "real_repair_allowed": bool(gate.get("real_repair_allowed")),
                   "formal_performance_eligible": bool(formal.get("formal_performance_eligible"))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
