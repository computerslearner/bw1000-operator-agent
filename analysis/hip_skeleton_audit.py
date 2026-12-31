"""Independent fail-closed auditor for `agent.hip_skeleton_agent` campaigns and 4-arm ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

from optimization.hip_multishape import HIPLaunchSpec, classify_operator_shape
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.contract import ROOT

BLIND_FORBIDDEN_KEYS = (
    "shape_timings",
    "g0_median_us",
    "vs_pytorch_speedup",
    "min_speedup_vs_g0",
    "regime_geomean_vs_g0",
    "vgpr_count",
    "lds_total_bytes",
    "l1_stall_pct",
    "l2_hit_pct",
    "l2_read_amplification",
    "static_isa",
    "pmc",
)

WALL_ONLY_FORBIDDEN_KEYS = (
    "vgpr_count",
    "lds_total_bytes",
    "l1_stall_pct",
    "l2_hit_pct",
    "l2_read_amplification",
    "static_isa",
    "isa_diff",
    "numeric_precision_hint",
)

DEBUGGER_LEAK_TOKENS = (
    "failing_hip_source",
    "failure_diagnostic",
    "failed_stage",
)

SECRET_LEAK_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"Bearer\s+[A-Za-z0-9_.-]{16,}"),
)


def _assert_no_secret_leak(text: str, label: str) -> None:
    for pat in SECRET_LEAK_PATTERNS:
        if pat.search(text):
            raise ValueError(f"secret token leak detected in {label}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_receipt_dir(folder: Path) -> dict[str, Any]:
    req = folder / "request.json"
    resp = folder / "response.json"
    state_p = folder / "request-state.json"
    if not (req.is_file() and state_p.is_file() and resp.is_file()):
        raise ValueError(f"incomplete receipt dir: {folder}")
    state = json.loads(state_p.read_text(encoding="utf-8"))
    if state.get("request_sha256") != _sha256(req):
        raise ValueError(f"request SHA-256 mismatch: {folder}")
    if state.get("response_sha256") != _sha256(resp):
        raise ValueError(f"response SHA-256 mismatch: {folder}")
    req_raw = req.read_text(encoding="utf-8")
    resp_raw = resp.read_text(encoding="utf-8")
    _assert_no_secret_leak(req_raw, str(req))
    _assert_no_secret_leak(resp_raw, str(resp))
    _assert_no_secret_leak(state_p.read_text(encoding="utf-8"), str(state_p))
    req_obj = json.loads(req_raw)
    # Extract user message payload for exact anti-leakage checks (supports both chat/completions and /v1/responses)
    msgs = req_obj.get("messages") or []
    if msgs:
        user_text = msgs[-1]["content"]
    elif isinstance(req_obj.get("input"), str):
        user_text = req_obj["input"]
    else:
        user_text = json.dumps(req_obj)
    return {
        "folder": str(folder),
        "role": state.get("role"),
        "user_text": user_text,
        "prompt_tokens": int(state.get("prompt_tokens") or 0),
        "completion_tokens": int(state.get("completion_tokens") or 0),
    }


def audit_skeleton_campaign(run_dir: Path | str, *, holdout_specs: Sequence[Path | str] | None = None) -> dict[str, Any]:
    root = Path(run_dir)
    plan_raw = (root / "campaign_plan.json").read_text(encoding="utf-8")
    traj_raw = (root / "trajectory.json").read_text(encoding="utf-8")
    _assert_no_secret_leak(plan_raw, str(root / "campaign_plan.json"))
    _assert_no_secret_leak(traj_raw, str(root / "trajectory.json"))
    plan = json.loads(plan_raw)
    traj = json.loads(traj_raw)
    if traj.get("plan") != plan:
        raise ValueError("trajectory plan differs from campaign_plan.json")

    arm = plan["arm"]
    task_key = plan["task_key"]
    regime_mode = str(plan.get("regime_mode") or (traj.get("portfolio") or {}).get("regime_mode") or "prior")
    if regime_mode not in ("prior", "single"):
        raise ValueError(f"invalid regime_mode in campaign_plan: {regime_mode!r}")
    receipts: list[dict[str, Any]] = []
    folders = {p.parent for name in ("request-state.json", "request.json", "response.json")
               for p in root.rglob(name)}
    for folder in sorted(folders):
        rec = _verify_receipt_dir(folder)
        receipts.append(rec)
        role = rec["role"]
        user_text = rec["user_text"]
        if role in ("judge", "coder"):
            if arm == "blind_hip":
                for k in BLIND_FORBIDDEN_KEYS:
                    if f'"{k}"' in user_text:
                        raise ValueError(f"blind_hip leakage: forbidden key {k!r} in {rec['folder']}")
            elif arm == "wall_only":
                for k in WALL_ONLY_FORBIDDEN_KEYS:
                    if f'"{k}"' in user_text:
                        raise ValueError(f"wall_only leakage: forbidden key {k!r} in {rec['folder']}")
            for tok in DEBUGGER_LEAK_TOKENS:
                if f'"{tok}"' in user_text:
                    raise ValueError(f"debugger leakage into {role} at {rec['folder']}: {tok!r}")

    ledger = traj["cost_ledger"]
    if ledger.get("total_requests") != len(receipts):
        raise ValueError(f"request count mismatch: ledger={ledger.get('total_requests')} vs receipts={len(receipts)}")
    if ledger.get("prompt_tokens") != sum(r["prompt_tokens"] for r in receipts):
        raise ValueError("prompt token ledger mismatch")
    if ledger.get("completion_tokens") != sum(r["completion_tokens"] for r in receipts):
        raise ValueError("completion token ledger mismatch")
    if int(ledger.get("core_slot_promoted", 0)) > int(ledger.get("core_slot_attempts", 0)):
        raise ValueError("core_slot_promoted exceeds core_slot_attempts")
    if int(ledger.get("epilogue_slot_promoted", 0)) > int(ledger.get("epilogue_slot_attempts", 0)):
        raise ValueError("epilogue_slot_promoted exceeds epilogue_slot_attempts")

    if holdout_specs is not None:
        specs = [Path(p) for p in holdout_specs]
    else:
        plan_hspec = plan.get("holdout_spec")
        if plan_hspec:
            hp = Path(str(plan_hspec))
            specs = [hp if hp.is_absolute() else (ROOT / hp)]
        else:
            specs = [ROOT / "configs/paired_agent_holdout_v1.json"]
    holdout_routes: list[dict[str, Any]] = []
    portfolio = traj.get("portfolio")
    final = traj.get("final_eval") or {}
    if portfolio is None or final.get("final_eval_status") != "provisional_pass":
        return {
            "verdict": "GENERATION_FAILED" if portfolio is None else "FINAL_EVAL_FAILED",
            "task_key": task_key,
            "arm": arm,
            "regime_mode": regime_mode,
            "holdout_spec": str(plan.get("holdout_spec") or "configs/paired_agent_holdout_v1.json"),
            "receipts_verified": len(receipts),
            "summary": traj["summary"],
            "cost_ledger": ledger,
            "holdout_routes": holdout_routes,
        }
    spec_path = Path(plan["shape_spec"])
    spec = load_shape_spec(spec_path if spec_path.is_absolute() else ROOT / spec_path)
    expected = {row["shape_id"] for row in task_shapes(task_key, spec=spec)}
    metrics = final.get("final_metrics") or {}
    if not expected or set(metrics) != expected:
        raise ValueError("final metrics do not cover exactly the registered shapes")
    for sid, row in metrics.items():
        speed = row.get("vs_pytorch_speedup")
        if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"invalid final speedup for {sid}")
    variants = portfolio.get("variants", {})
    axes = tuple(portfolio["abi"]["axes"])
    arity = len(portfolio["abi"]["args"])
    for spec_path in specs:
        if not spec_path.is_file():
            continue
        spec = load_shape_spec(spec_path)
        if task_key not in {r["task_key"] for r in spec["tasks"]}:
            continue
        for row in task_shapes(task_key, spec=spec):
            dims = [int(v) for v in row["values"]]
            route = classify_operator_shape(
                task_key,
                dims,
                custom_splits=portfolio.get("custom_splits") or (),
                regime_mode=regime_mode,
            )
            var = variants.get(route["regime_id"]) or variants.get("__default__")
            resolved = HIPLaunchSpec.from_dict(var["launch_spec"]).resolve_for_dims(axes, dims, arity) if var else None
            holdout_routes.append({"shape_id": row["shape_id"], "regime_id": route["regime_id"], "routed_variant": var is not None, "grid": resolved["grid"] if resolved else None})

    return {
        "verdict": "PASS",
        "task_key": task_key,
        "arm": arm,
        "regime_mode": regime_mode,
        "holdout_spec": str(plan.get("holdout_spec") or "configs/paired_agent_holdout_v1.json"),
        "receipts_verified": len(receipts),
        "summary": traj["summary"],
        "cost_ledger": ledger,
        "holdout_routes": holdout_routes,
    }


def audit_ablation_suite(suite_dir: Path | str) -> dict[str, Any]:
    root = Path(suite_dir)
    suite = json.loads((root / "ablation_suite.json").read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    lines = [
        f"### Skeleton Agent 4-Arm Ablation: `{suite['task_key']}` (Card `{suite.get('device_index')}` / `{suite.get('device_pci')}`)",
        "",
        "| Arm | Audit | `>=1.5x vs PT` | Geomean `vs G0` | Geomean `vs PT` | Promoted Regimes | Reqs (Dbg) | Tokens | Skel/Custom |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    if not suite["arms"] or len(set(suite["arms"])) != len(suite["arms"]):
        raise ValueError("empty or duplicate ablation arms")
    for arm in suite["arms"]:
        aud = audit_skeleton_campaign(root / arm)
        if aud["task_key"] != suite["task_key"] or aud["arm"] != arm:
            raise ValueError("ablation task or arm mismatch")
        results[arm] = aud
        if aud["verdict"] != "PASS":
            lines.append(f"| `{arm}` | **{aud['verdict']}** | — | — | — | — | — | — | — |")
            continue
        sm = aud["summary"]
        ld = aud["cost_ledger"]
        lines.append(
            f"| `{arm}` | **{aud['verdict']}** | `{sm['pass_1_5x_g0']}/10 -> {sm['pass_1_5x_opt']}/10` "
            f"| `{sm['geomean_vs_g0']}x` | `{sm['geomean_g0_vs_pytorch']}x -> {sm['geomean_opt_vs_pytorch']}x` "
            f"| {len(sm['promoted_regimes'])} | {ld['total_requests']} ({ld['debugger_requests']}) "
            f"| {ld['prompt_tokens'] + ld['completion_tokens']} | {ld['skeleton_attempts']}/{ld['custom_hip_attempts']} |"
        )
    md = "\n".join(lines) + "\n"
    (root / "ablation_audit.md").write_text(md, encoding="utf-8")
    verdict = "PASS" if all(a["verdict"] == "PASS" for a in results.values()) else "FAIL"
    out = {"verdict": verdict, "task_key": suite["task_key"], "arms": results, "markdown": md}
    (root / "ablation_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--suite", action="store_true")
    args = p.parse_args(argv)
    res = audit_ablation_suite(args.path) if args.suite else audit_skeleton_campaign(args.path)
    print(res["markdown"] if args.suite else json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
