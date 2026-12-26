"""Freeze and validate the paired-agent ablation protocol before dispatch."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.contract import ROOT
from runner.task_registry import get_task_adapter
from optimization.shape_registry import load_shape_spec, shape_set_digest


CONFIG = ROOT / "configs/paired_agent_freeze_v1.json"
OUTPUT = ROOT / "流程/实施证据/多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-freeze-v1.json"
HOLDOUT_SPEC = ROOT / "configs/paired_agent_holdout_v1.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_digest(value: object) -> str:
    """Digest protocol data without depending on whitespace or key order."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def shape_binding(config: dict) -> dict:
    if not HOLDOUT_SPEC.is_file():
        raise FileNotFoundError(HOLDOUT_SPEC)
    spec = load_shape_spec(HOLDOUT_SPEC)
    targets = config["targets"]
    if spec["spec_version"] != "paired-agent-holdout-v1" or spec["tasks"] != targets:
        raise ValueError("paired-agent holdout registry differs from the frozen protocol")
    return {
        "version": "paired-agent-holdout-v1",
        "source": str(HOLDOUT_SPEC.relative_to(ROOT)).replace("\\", "/"),
        "shape_set_sha256": shape_set_digest(spec),
        "tasks": {
            row["task_key"]: {
                "family": row["family"],
                "shape_ids": [shape["shape_id"] for shape in row["shapes"]],
                "task_contract_sha256": get_task_adapter(row["task_key"]).contract_hash(str(HOLDOUT_SPEC)),
            }
            for row in targets
        },
    }


def validate(config: dict) -> None:
    if config.get("schema_version") != "paired-agent-freeze-v1":
        raise ValueError("unsupported paired-agent freeze schema")
    targets = config.get("targets")
    if not isinstance(targets, list) or len(targets) != 3:
        raise ValueError("the frozen study must contain three target operators")
    seen = set()
    for task in targets:
        key = task.get("task_key")
        shapes = task.get("shapes")
        if not isinstance(key, str) or not isinstance(shapes, list) or len(shapes) != 2:
            raise ValueError("each target must contain two held-out shapes")
        if key in seen:
            raise ValueError("duplicate target task")
        seen.add(key)
        shape_ids = set()
        for shape in shapes:
            required = {"shape_id", "bucket", "source", "dtype", "layout", "stage", "axes", "values"}
            if not required.issubset(shape) or shape["shape_id"] in shape_ids:
                raise ValueError(f"invalid or duplicate shape in {key}")
            shape_ids.add(shape["shape_id"])
            if shape["source"] != "held-out-engineering" or len(shape["axes"]) != len(shape["values"]):
                raise ValueError(f"shape provenance or axes mismatch in {key}")
            if any(type(value) is not int or value <= 0 for value in shape["values"]):
                raise ValueError(f"shape values must be positive integers in {key}")
    arms = config.get("arms")
    expected = {"fixed", "blind_single_g0", "feedback_single_g0", "diverse_recovery"}
    if set(arms or {}) != expected:
        raise ValueError("frozen arm set changed")
    slots = {row["candidate_slots"] for row in arms.values()}
    if slots != {4}:
        raise ValueError("all arms must have four candidate slots")
    budgets = {name: row["model_requests"] for name, row in arms.items()}
    if budgets != {"fixed": 0, "blind_single_g0": 4, "feedback_single_g0": 4, "diverse_recovery": 4}:
        raise ValueError("model request budgets changed")
    seeds = config.get("model", {}).get("seeds")
    if seeds != [11, 23, 37] or len(set(seeds)) != 3:
        raise ValueError("the three model seeds must remain explicitly frozen")
    expected_g0 = {"fixed": 0, "blind_single_g0": 1, "feedback_single_g0": 1, "diverse_recovery": 2}
    if {name: row.get("initial_g0_candidates") for name, row in arms.items()} != expected_g0:
        raise ValueError("initial G0 candidate counts changed")
    if arms["diverse_recovery"].get("first_round_selection") != "retain_one_by_same_card_pairing":
        raise ValueError("diverse recovery must select one G0 by same-card pairing")
    protocol = config.get("protocol", {})
    if protocol.get("a_a_processes") != 2 or protocol.get("ab_processes") != 3:
        raise ValueError("paired process counts changed")
    if float(protocol.get("schedule_seed")) != 17:
        raise ValueError("schedule seed changed")


def freeze(config_path: Path = CONFIG, output: Path = OUTPUT) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate(config)
    source_paths = [
        "agent/diverse_generation.py",
        "optimization/continuous_inheritance.py",
        "scripts/paired_agent_pilot.py",
        "scripts/paired_agent_worker.py",
        "runner/device_pool.py",
        "runner/timing.py",
        "runner/task_registry.py",
        "runner/weekly.py",
        "optimization/shape_registry.py",
        "optimization/v2_contract.py",
        "scripts/paired_agent_holdout_controller.py",
        "scripts/prepare_paired_agent_holdout.py",
        "configs/thesis_dev_v2_shapes.json",
        "configs/paired_agent_holdout_v1.json",
    ]
    source_hashes = {}
    for relative in source_paths:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        source_hashes[relative] = digest(path)
    frozen = {
        "schema_version": "paired-agent-freeze-record-v1",
        "status": "protocol_frozen_pending_execution",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "config_sha256": digest(config_path),
        "source_hashes": source_hashes,
        "shape_binding": shape_binding(config),
        "protocol": config,
        "execution": {
            "model_dispatched": False,
            "device_runs": 0,
            "primary_result": None,
            "post_hoc_reopen_allowed": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    path = freeze(args.config.resolve(), args.output.resolve())
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
