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
from optimization.hip_patch_normalizer import normalize_feedback_patch
from optimization.hip_portfolio import HIPShapePortfolio
from optimization.hardware_snapshot import load_snapshot, snapshot_digest
from agent.hip_shape_feedback import ShapeAwareFeedbackController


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
        shape_id=args.shape,
        shape_values=args.shape_values,
        shape_role=args.shape_role,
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
    if response.get("action") == "patch" and isinstance(response.get("patch"), str):
        normalized = normalize_feedback_patch(response["patch"])
        response = {**response, "patch": normalized.patch}
        provenance = {**provenance, "patch_normalization": normalized.to_dict()}
    campaign = FeedbackCampaign(store, max_candidates=1, max_repairs=1)
    attempt = campaign.apply_response(args.parent, response,
                                      allowed_families=args.allowed_family or ("algorithm_structure", "parallel_mapping", "memory_pipeline"),
                                      provenance=provenance, shape_id=args.shape)
    result = attempt.to_dict()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def create_portfolio(args: argparse.Namespace) -> dict:
    store = HIPCandidateStore(Path(args.store) if args.store else None or HIPCandidateStore().directory)
    bindings = read_json(Path(args.bindings))
    portfolio = HIPShapePortfolio.create(
        store=store,
        task_key=args.task,
        task_hash=args.task_hash,
        hardware_snapshot_sha256=args.hardware_snapshot_sha256,
        bindings=bindings,
        required_shapes=args.required_shape,
        formal_performance_eligible=args.formal_performance_eligible,
    )
    portfolio.save(args.out)
    return portfolio.to_dict()


def _read_shape_history(path: str | None) -> list[dict]:
    if not path:
        return []
    value = read_json(Path(path))
    rows = value.get("attempts", value.get("history"))
    if not isinstance(rows, list):
        raise ValueError("shape history JSON must contain an attempts or history list")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("shape history rows must be objects")
    return [dict(row) for row in rows]


def _read_shape_board(path: str | None) -> list[dict]:
    if not path:
        return []
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = value if isinstance(value, list) else value.get("shape_board") if isinstance(value, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("shape board JSON must be a list or contain shape_board")
    return [dict(row) for row in rows]


def _shape_request(args):
    store = HIPCandidateStore(Path(args.store) if args.store else None or HIPCandidateStore().directory)
    shape = read_json(Path(args.shape))
    contract = read_json(Path(args.contract))
    parent = store.load(args.parent, task_key=contract["task_key"], task_hash=contract["task_hash"])
    profile = load_profile(args.profile, candidate_id=parent.id, shape_id=shape["shape_id"])
    hardware = load_snapshot(args.hardware)
    controller = ShapeAwareFeedbackController(store)
    request = controller.build_request(
        mode=args.mode, parent_id=args.parent, shape=shape, profile=profile,
        hardware_card=hardware, task_contract=contract,
        shape_board=_read_shape_board(args.shape_board),
        history_summary=_read_shape_history(args.history),
    )
    return controller, request


def make_shape_context(args) -> dict:
    _, request = _shape_request(args)
    result = {"request": request.to_dict(), "context": request.context}
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(output), **request.to_dict()}


def apply_shape_response(args) -> dict:
    controller, request = _shape_request(args)
    response = read_json(Path(args.response))
    attempt = controller.apply_feedback_response(request, parent_id=args.parent, response=response)
    result = {"request": request.to_dict(), "attempt": attempt.to_dict()}
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    reg.add_argument("--shape")
    reg.add_argument("--shape-values", nargs="+", type=int)
    reg.add_argument("--shape-role", choices=("candidate", "fallback", "control"), default="fallback")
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
    apply.add_argument("--shape", default="L04")
    portfolio = sub.add_parser("portfolio")
    portfolio.add_argument("--task", default="matmul_bias_silu_v1")
    portfolio.add_argument("--task-hash", required=True)
    portfolio.add_argument("--hardware-snapshot-sha256", required=True)
    portfolio.add_argument("--bindings", required=True, help="JSON object keyed by shape ID")
    portfolio.add_argument("--required-shape", action="append", required=True)
    portfolio.add_argument("--formal-performance-eligible", action="store_true")
    portfolio.add_argument("--out", required=True)
    portfolio.add_argument("--store")
    shape_ctx = sub.add_parser("shape-context", help="Build one shape-aware single-Agent context.")
    shape_ctx.add_argument("--parent", required=True)
    shape_ctx.add_argument("--profile", required=True)
    shape_ctx.add_argument("--shape", required=True)
    shape_ctx.add_argument("--hardware", required=True)
    shape_ctx.add_argument("--contract", required=True)
    shape_ctx.add_argument("--history")
    shape_ctx.add_argument("--shape-board")
    shape_ctx.add_argument("--mode", choices=("diagnosis", "plan", "code", "repair", "decision"), default="diagnosis")
    shape_ctx.add_argument("--out", required=True)
    shape_ctx.add_argument("--store")
    shape_apply = sub.add_parser("shape-apply-response", help="Gate one shape-scoped Agent response.")
    shape_apply.add_argument("--parent", required=True)
    shape_apply.add_argument("--profile", required=True)
    shape_apply.add_argument("--shape", required=True)
    shape_apply.add_argument("--hardware", required=True)
    shape_apply.add_argument("--contract", required=True)
    shape_apply.add_argument("--response", required=True)
    shape_apply.add_argument("--history")
    shape_apply.add_argument("--shape-board")
    shape_apply.add_argument("--mode", choices=("code", "repair"), default="code")
    shape_apply.add_argument("--out")
    shape_apply.add_argument("--store")
    args = parser.parse_args()
    if args.command == "validate":
        result = {"status": "passed", "config": str(Path(args.config).resolve()), "schema_version": validate_config(Path(args.config))["schema_version"]}
    elif args.command == "prepare":
        result = prepare(args)
    elif args.command == "register-g0":
        result = register_g0(args)
    elif args.command == "context":
        result = make_context(args)
    elif args.command == "apply-response":
        result = apply_response(args)
    elif args.command == "portfolio":
        result = create_portfolio(args)
    elif args.command == "shape-context":
        result = make_shape_context(args)
    else:
        result = apply_shape_response(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

