"""Prepare the executable contract manifest for the paired-agent holdout study.

This command performs no model request and no GPU execution.  It validates the
frozen holdout registry through the real TaskAdapter path and records the
contract hashes that a later server run must use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from optimization.shape_registry import (
    PAIRED_AGENT_SHAPE_SPEC_VERSION,
    load_shape_spec,
    shape_set_digest,
    task_shapes,
)
from optimization.v2_contract import contract_manifest
from runner.contract import ROOT
from runner.task_registry import get_task_adapter


SPEC = ROOT / "configs/paired_agent_holdout_v1.json"
DEFAULT_OUTPUT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-readiness-v1.json"
TASKS = ("matmul_v1", "layernorm_compat_v1", "reduce_sum_v1")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(spec_path: Path = SPEC) -> dict:
    spec = load_shape_spec(spec_path)
    if spec["spec_version"] != PAIRED_AGENT_SHAPE_SPEC_VERSION:
        raise ValueError("paired-agent preparation requires the holdout registry")
    if tuple(row["task_key"] for row in spec["tasks"]) != TASKS:
        raise ValueError("holdout task order differs from the frozen protocol")
    shape_digest = shape_set_digest(spec)
    records = {}
    for task_key in TASKS:
        adapter = get_task_adapter(task_key)
        rows, policy = adapter.load_contract("all", shape_spec=str(spec_path))
        expected_ids = {row["shape_id"] for row in task_shapes(task_key, spec=spec)}
        performance = [row for row in rows if row.get("pattern") == "uniform"]
        if {row["shape_id"] for row in performance} != expected_ids:
            raise ValueError(f"performance rows do not cover {task_key}")
        contract = contract_manifest(task_key, spec=spec)
        records[task_key] = {
            "task_hash": adapter.contract_hash(str(spec_path)),
            "shape_set_version": policy["shape_set_version"],
            "shape_set_sha256": policy["shape_set_sha256"],
            "shape_ids": sorted(expected_ids),
            "performance_shape_count": len(expected_ids),
            "uniform_case_count": len(performance),
            "special_case_ids": [row["case_id"] for row in contract["specials"]],
            "lifecycle_shape_id": contract["lifecycle_shape_id"],
            "total_contract_rows": len(rows),
        }
    return {
        "schema_version": "paired-agent-holdout-readiness-v1",
        "status": "ready_for_server_input_materialization",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "shape_spec": str(spec_path.relative_to(ROOT)).replace("\\", "/"),
        "shape_spec_sha256": digest(spec_path),
        "shape_set_version": spec["spec_version"],
        "shape_set_sha256": shape_digest,
        "model_dispatched": False,
        "device_runs": 0,
        "tasks": records,
        "next_gate": "materialize_saved_inputs_on_BW1000_then_bind_each_candidate_to_the_recorded_task_hash",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    spec_path = args.spec.resolve()
    record = prepare(spec_path)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": record["status"], "output": str(output), "shape_set_sha256": record["shape_set_sha256"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
