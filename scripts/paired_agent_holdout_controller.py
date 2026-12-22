"""Build and audit the executable plan for the paired-agent holdout study.

The controller is deliberately side-effect free.  It does not call the model
or the device.  It turns the frozen protocol, readiness manifest and reviewed
G0/A-A reports into a machine-checkable dispatch plan for the Linux runner.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runner.contract import ROOT


CONFIG = ROOT / "configs/paired_agent_freeze_v1.json"
READINESS = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-readiness-v1.json"
DEFAULT_OUTPUT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-execution-plan-v1.json"
TASKS = ("matmul_v1", "layernorm_compat_v1", "reduce_sum_v1")
ARMS = ("fixed", "blind_single_g0", "feedback_single_g0", "diverse_recovery")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_plan(config_path: Path = CONFIG, readiness_path: Path = READINESS) -> dict[str, Any]:
    config = read(config_path)
    readiness = read(readiness_path)
    if readiness.get("status") != "ready_for_server_input_materialization":
        raise ValueError("holdout readiness is not in its pre-dispatch state")
    if readiness.get("shape_set_version") != "paired-agent-holdout-v1":
        raise ValueError("wrong holdout shape-set version")
    if tuple(readiness.get("tasks", {})) != TASKS:
        raise ValueError("readiness task order differs from the frozen protocol")
    if config.get("model", {}).get("seeds") != [11, 23, 37]:
        raise ValueError("model seeds differ from the frozen protocol")
    arms = config.get("arms", {})
    if tuple(arms) != ARMS:
        raise ValueError("arm set differs from the frozen protocol")
    sequences = []
    for task_key in TASKS:
        binding = readiness["tasks"][task_key]
        for seed in config["model"]["seeds"]:
            for arm in ARMS:
                arm_config = arms[arm]
                sequences.append({
                    "sequence_id": f"{task_key}-{seed}-{arm}",
                    "task_key": task_key,
                    "seed": seed,
                    "arm": arm,
                    "task_hash": binding["task_hash"],
                    "shape_set_sha256": binding["shape_set_sha256"],
                    "shape_ids": binding["shape_ids"],
                    "candidate_slots": arm_config["candidate_slots"],
                    "model_requests": arm_config["model_requests"],
                    "initial_g0_candidates": arm_config["initial_g0_candidates"],
                    "first_round_selection": arm_config["first_round_selection"],
                    "status": "pending",
                })
    return {
        "schema_version": "paired-agent-holdout-execution-plan-v1",
        "status": "baseline_and_aa_ready_pending_model_dispatch",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "readiness": str(readiness_path.relative_to(ROOT)).replace("\\", "/"),
        "shape_set_sha256": readiness["shape_set_sha256"],
        "model_dispatched": False,
        "device_runs": 0,
        "sequence_count": len(sequences),
        "sequences": sequences,
        "dispatch_order": "fixed_then_blind_then_feedback_then_diverse_per_task_and_seed",
        "promotion_rule": "only_same_card_three_AB_and_full_correctness_can_promote; failed_candidates_never_become_parents",
        "next_gate": "attach_reviewed_g0_and_two_AA_reports_per_sequence_before_model_dispatch",
    }


def audit_report(report: dict[str, Any], *, task_key: str, task_hash: str, pci: str) -> None:
    if report.get("task_key") != task_key or report.get("task_hash") != task_hash:
        raise ValueError(f"report contract mismatch for {task_key}")
    if report.get("shape_set_version") != "paired-agent-holdout-v1":
        raise ValueError(f"report shape-set mismatch for {task_key}")
    if report.get("shape_set_sha256") is None:
        raise ValueError(f"report has no shape-set digest for {task_key}")
    if report.get("status") != "provisional_pass" or report.get("correctness", {}).get("status") != "provisional_pass":
        raise ValueError(f"report did not pass correctness for {task_key}")
    if report.get("device", {}).get("pci_bus_id") != pci:
        raise ValueError(f"report PCI mismatch for {task_key}")
    shape_ids = {row.get("shape_id") for row in report.get("coverage", [])}
    if shape_ids != {"H01", "H02"}:
        raise ValueError(f"report coverage mismatch for {task_key}")


def aa_drift(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if len(reports) != 2:
        raise ValueError("exactly two A/A reports are required")
    by_shape: dict[str, list[float]] = {}
    for report in reports:
        for row in report.get("timing", {}).get("shapes", []):
            ratio = float(row.get("wall_speedup"))
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("A/A timing ratio must be finite and positive")
            by_shape.setdefault(row["shape_id"], []).append(ratio)
    if set(by_shape) != {"H01", "H02"} or any(len(values) != 2 for values in by_shape.values()):
        raise ValueError("A/A reports must cover H01 and H02 exactly twice")
    ratios = {shape: values[0] / values[1] for shape, values in by_shape.items()}
    drift = max(max(value, 1.0 / value) - 1.0 for value in ratios.values())
    return {
        "ratios": ratios,
        "max_relative_drift": drift,
        "promotion_margin": max(0.03, 3.0 * drift),
        "stable": drift <= 0.10,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--readiness", type=Path, default=READINESS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plan = build_plan(args.config.resolve(), args.readiness.resolve())
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": plan["status"], "sequence_count": plan["sequence_count"], "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
