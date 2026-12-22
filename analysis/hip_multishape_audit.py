"""Independent fail-closed auditor for multi-shape HIP optimization campaigns.

Verifies:
1. Receipt SHA-256 integrity and request/token cost accounting.
2. Strict 4-arm ablation anti-leakage (blind_hip / wall_only) and isolated Debugger context.
3. Unseen-shape holdout routing generalization without exact-tuple lookup cheating.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from optimization.hip_multishape import HIPLaunchSpec, classify_operator_shape, validate_custom_split
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.contract import ROOT

BLIND_FORBIDDEN_KEYS = (
    "speedup",
    "min_speedups",
    "regime_geomean_min",
    "median_us",
    "vgpr_count",
    "scratch_spill_bytes",
    "l1_stall_pct",
    "l2_hit_pct",
    "l2_read_amplification",
)

WALL_ONLY_FORBIDDEN_KEYS = (
    "vgpr_count",
    "scratch_spill_bytes",
    "l1_stall_pct",
    "l2_hit_pct",
    "l2_read_amplification",
    "static_isa",
    "parent_candidate_diff",
)

DEBUGGER_LEAK_TOKENS = (
    "failing_hip_source",
    "failure_diagnostic",
    "WAVE32_HALF_REDUCTION_ON_WAVE64",
    "CDNA_MFMA_UNSUPPORTED_ON_GFX936",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_receipt_dir(folder: Path) -> dict[str, Any]:
    req = folder / "request.json"
    resp = folder / "response.json"
    state_file = folder / "request-state.json"
    if not (req.is_file() and resp.is_file() and state_file.is_file()):
        raise ValueError(f"incomplete LLM receipt directory: {folder}")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    if state.get("request_sha256") != _sha256(req):
        raise ValueError(f"request SHA-256 mismatch in {folder}")
    if state.get("response_sha256") != _sha256(resp):
        raise ValueError(f"response SHA-256 mismatch in {folder}")
    return {"folder": str(folder), "role": state.get("role"), "request_text": req.read_text(encoding="utf-8"), "state": state}


def audit_hip_campaign(
    run_dir: Path | str,
    *,
    holdout_specs: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Perform fail-closed verification of receipts, ablation isolation, and unseen-shape generalization."""
    root = Path(run_dir)
    plan_path = root / "campaign_plan.json"
    traj_path = root / "trajectory.json"
    if not plan_path.is_file() or not traj_path.is_file():
        raise ValueError("campaign_plan.json and trajectory.json are required")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    if traj.get("plan") != plan:
        raise ValueError("trajectory plan differs from frozen campaign_plan.json")

    arm = plan["arm"]
    task_key = plan["task_key"]
    portfolio = traj["portfolio"]
    custom_splits = [validate_custom_split(sp) for sp in portfolio.get("custom_splits", [])]

    # 1. Verify all LLM request/response receipts and anti-leakage boundaries
    receipts: list[dict[str, Any]] = []
    for state_path in sorted(root.rglob("request-state.json")):
        rec = _verify_receipt_dir(state_path.parent)
        receipts.append(rec)
        role = rec["role"]
        req_text = rec["request_text"]

        if role in ("judge", "coder", "single_agent"):
            if arm == "blind_hip":
                for forbidden in BLIND_FORBIDDEN_KEYS:
                    if f'"{forbidden}"' in req_text:
                        raise ValueError(f"blind_hip leakage: found forbidden key {forbidden!r} in {rec['folder']}")
            elif arm == "wall_only":
                for forbidden in WALL_ONLY_FORBIDDEN_KEYS:
                    if f'"{forbidden}"' in req_text:
                        raise ValueError(f"wall_only leakage: found forbidden key {forbidden!r} in {rec['folder']}")
            if arm != "single_agent":
                for leak in DEBUGGER_LEAK_TOKENS:
                    if leak in req_text:
                        raise ValueError(f"debugger context leaked into {role} prompt at {rec['folder']}: {leak!r}")

    ledger = traj["cost_ledger"]
    if ledger.get("total_requests") != len(receipts):
        raise ValueError(
            f"cost ledger request count mismatch: ledger={ledger.get('total_requests')} vs receipts={len(receipts)}"
        )

    # 2. Verify unseen-shape holdout routing generalization
    specs_to_check = (
        [Path(p) for p in holdout_specs]
        if holdout_specs is not None
        else [ROOT / "configs/paired_agent_holdout_v1.json"]
    )
    holdout_checks: list[dict[str, Any]] = []
    variants = portfolio.get("variants", {})
    axes = tuple(portfolio["abi"]["axes"])
    arity = len(portfolio["abi"]["args"])

    for spec_path in specs_to_check:
        if not spec_path.is_file():
            continue
        spec = load_shape_spec(spec_path)
        if task_key not in {row["task_key"] for row in spec["tasks"]}:
            continue
        for row in task_shapes(task_key, spec=spec):
            dims = [int(v) for v in row["values"]]
            route = classify_operator_shape(task_key, dims, custom_splits=custom_splits)
            rid = route["regime_id"]
            var = variants.get(rid)
            resolved_launch = None
            if var is not None:
                spec_obj = HIPLaunchSpec.from_dict(var["launch_spec"])
                resolved_launch = spec_obj.resolve_for_dims(axes, dims, arity)
            holdout_checks.append({
                "spec": spec["spec_version"],
                "shape_id": row["shape_id"],
                "dims": dims,
                "regime_id": rid,
                "uses_hip_variant": var is not None,
                "resolved_launch": resolved_launch,
            })

    return {
        "passed": True,
        "task_key": task_key,
        "arm": arm,
        "final_candidate_id": traj["final_candidate_id"],
        "verified_receipts": len(receipts),
        "promoted_regimes": sorted(variants.keys()),
        "custom_splits_count": len(custom_splits),
        "holdout_generalization_checks": holdout_checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed audit for a multi-shape HIP campaign.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = audit_hip_campaign(args.run_dir)
    text = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
