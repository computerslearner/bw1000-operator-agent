"""Command-line entry point for the single HIP feedback-Agent pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "optimization").is_dir():
    for parent in Path(__file__).resolve().parents:
        if (parent / "optimization").is_dir():
            ROOT = parent
            break
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization.hip_candidates import HIPCandidateStore
from optimization.hip_campaign import FeedbackCampaign, build_feedback_context
from optimization.hip_profile import load_profile
from optimization.hardware_snapshot import load_snapshot, snapshot_digest


CONFIG = (ROOT / "学习/第六周任务/hip_agent/config.json") if (ROOT / "学习").is_dir() else Path(__file__).with_name("config.json")


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def validate_config(path: Path = CONFIG) -> dict:
    config = read_json(path)
    required = {"schema_version", "purpose", "frozen_parent", "task", "hardware", "agent", "gates", "stages"}
    if set(config) != required or config["schema_version"] != "hip-feedback-agent-v1":
        raise ValueError("invalid HIP feedback Agent config")
    task = config["task"]
    if task.get("task_key") != "matmul_bias_silu_v1":
        raise ValueError("pilot task must be matmul_bias_silu_v1")
    if task.get("main_shape", {}).get("id") != "L04":
        raise ValueError("pilot main shape must be L04")
    if config["agent"].get("max_new_candidates") != 1 or config["agent"].get("max_repairs") != 1:
        raise ValueError("pilot budget must remain one candidate and one repair")
    if not config["gates"].get("correctness_before_timing"):
        raise ValueError("correctness-before-timing gate is mandatory")
    return config


def prepare(args: argparse.Namespace) -> dict:
    config = validate_config(Path(args.config))
    hardware_path = Path(args.hardware).resolve()
    snapshot = load_snapshot(hardware_path)
    plan = {
        "schema_version": "hip-feedback-plan-v1",
        "config_path": str(Path(args.config).resolve()),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "task": config["task"],
        "frozen_parent": config["frozen_parent"],
        "hardware_snapshot": {
            "path": str(hardware_path), "sha256": hashlib.sha256(hardware_path.read_bytes()).hexdigest(),
            "canonical_digest": snapshot_digest(snapshot),
            "pci_bus_id": snapshot["identity"]["pci_bus_id"],
            "arch": snapshot["identity"]["arch"],
            "wavefront_size": snapshot["identity"].get("wavefront_size"),
            "compute_units": snapshot["identity"].get("compute_units"),
        },
        "steps": config["stages"],
        "gates": config["gates"],
        "status": "prepared_only",
        "formal_performance_eligible": False,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


def register_g0(args: argparse.Namespace) -> dict:
    store = HIPCandidateStore(Path(args.store) if args.store else None or HIPCandidateStore().directory)
    provenance = read_json(Path(args.provenance))
    candidate = store.register_g0(
        task_key=args.task, task_hash=args.task_hash, tilelang_source_sha256=args.tilelang_source_hash,
        hip_source=Path(args.hip_source).read_text(encoding="utf-8"), provenance=provenance,
    )
    return candidate.manifest


def make_context(args: argparse.Namespace) -> dict:
    store = HIPCandidateStore(Path(args.store) if args.store else None or HIPCandidateStore().directory)
    parent = store.load(args.parent)
    profile = load_profile(args.profile, candidate_id=parent.id, shape_id=args.shape)
    hardware = load_snapshot(args.hardware)
    contract = read_json(Path(args.contract))
    history = read_json(Path(args.history))["attempts"] if args.history else []
    context = build_feedback_context(parent=parent, task_contract=contract, profile=profile,
                                     hardware_snapshot=hardware, history=history,
                                     allowed_families=args.allowed_family or ("algorithm_structure", "parallel_mapping", "memory_pipeline"))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(context, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(output), "parent_id": parent.id, "profile_sha256": profile.get("binding", {}).get("source_sha256")}


def apply_response(args: argparse.Namespace) -> dict:
    store = HIPCandidateStore(Path(args.store) if args.store else None or HIPCandidateStore().directory)
    response = read_json(Path(args.response))
    provenance = read_json(Path(args.provenance)) if args.provenance else {}
    campaign = FeedbackCampaign(store, max_candidates=1, max_repairs=1)
    attempt = campaign.apply_response(args.parent, response,
                                      allowed_families=args.allowed_family or ("algorithm_structure", "parallel_mapping", "memory_pipeline"),
                                      provenance=provenance)
    result = attempt.to_dict()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate")
    check.add_argument("--config", default=str(CONFIG))
    prep = sub.add_parser("prepare")
    prep.add_argument("--hardware", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--config", default=str(CONFIG))
    reg = sub.add_parser("register-g0")
    reg.add_argument("--task", default="matmul_bias_silu_v1")
    reg.add_argument("--task-hash", required=True)
    reg.add_argument("--tilelang-source-hash", required=True)
    reg.add_argument("--hip-source", required=True)
    reg.add_argument("--provenance", required=True)
    reg.add_argument("--store")
    ctx = sub.add_parser("context")
    ctx.add_argument("--parent", required=True)
    ctx.add_argument("--profile", required=True)
    ctx.add_argument("--shape", default="L04")
    ctx.add_argument("--hardware", required=True)
    ctx.add_argument("--contract", required=True)
    ctx.add_argument("--history")
    ctx.add_argument("--allowed-family", action="append")
    ctx.add_argument("--out", required=True)
    ctx.add_argument("--store")
    apply = sub.add_parser("apply-response")
    apply.add_argument("--parent", required=True)
    apply.add_argument("--response", required=True)
    apply.add_argument("--provenance")
    apply.add_argument("--allowed-family", action="append")
    apply.add_argument("--out")
    apply.add_argument("--store")
    args = parser.parse_args()
    if args.command == "validate":
        result = {"status": "passed", "config": str(Path(args.config).resolve()), "schema_version": validate_config(Path(args.config))["schema_version"]}
    elif args.command == "prepare":
        result = prepare(args)
    elif args.command == "register-g0":
        result = register_g0(args)
    elif args.command == "context":
        result = make_context(args)
    else:
        result = apply_response(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

