"""Multi-shape native HIP optimization campaign controller and CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from agent.hip_roles import (
    ARMS,
    CODER_SCHEMA,
    CODER_SYSTEM,
    DEBUGGER_SCHEMA,
    DEBUGGER_SYSTEM,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM,
    SINGLE_AGENT_SCHEMA,
    SINGLE_AGENT_SYSTEM,
    RoleDispatcher,
    build_coder_payload,
    build_debugger_payload,
    build_judge_payload,
    build_single_agent_payload,
)
from optimization.candidates import CandidateStore
from optimization.hip_compiler import HIPCompilerBackend, MockHipccBackend, export_portfolio_device_package, make_synthetic_amdgpu_elf
from optimization.hip_isa_pmc import build_parent_candidate_diff
from optimization.hip_multishape import (
    HIPLaunchSpec,
    HIPRegimeVariant,
    MultiShapePortfolio,
    load_hip_regime_config,
    partition_task_shapes,
    register_portfolio_bundle,
    synthesize_candidate_files,
)
from optimization.hip_multishape_gate import evaluate_multishape_candidate
from optimization.hip_seed_extractor import (
    DEFAULT_FREEZE_ARCHIVE,
    build_task_abi_contract,
    extract_live_g0_hip_artifacts,
    initialize_portfolio_from_frozen_g0,
)
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class EvaluatorBackend(Protocol):
    def evaluate_all_shapes(
        self,
        candidate_id: str,
        device_package: Mapping[str, Any],
        work_dir: Path,
    ) -> dict[str, Any]: ...

    def compare_five_windows(
        self,
        parent_id: str,
        candidate_id: str,
        target_shape_ids: Sequence[str],
        work_dir: Path,
    ) -> list[dict[str, Any]]: ...

    def collect_triple_pmc(
        self,
        candidate_id: str,
        anchor_shape_id: str,
        work_dir: Path,
    ) -> dict[str, Any] | None: ...


class SimulatedEvaluatorBackend:
    """Deterministic offline evaluator for full-loop campaign testing without a BW1000 GPU."""

    def __init__(
        self,
        *,
        correctness_overrides: Mapping[str, dict[str, Any]] | None = None,
        speedups_by_call: Sequence[Mapping[str, float]] = (),
        pmc_by_call: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.correctness_overrides = dict(correctness_overrides or {})
        self._speedups = [dict(s) for s in speedups_by_call]
        self._pmcs = [dict(p) for p in pmc_by_call]
        self.eval_count = 0
        self.compare_count = 0

    def evaluate_all_shapes(
        self,
        candidate_id: str,
        device_package: Mapping[str, Any],
        work_dir: Path,
    ) -> dict[str, Any]:
        self.eval_count += 1
        key = f"eval-{self.eval_count}"
        if key in self.correctness_overrides:
            return dict(self.correctness_overrides[key])
        cases = [
            {"case_id": f"{k}_uniform", "shape_id": k, "status": "provisional_pass"}
            for k in device_package.get("cases", {})
        ]
        return {
            "status": "provisional_pass",
            "source_candidate_id": candidate_id,
            "correctness": {"cases": cases},
        }

    def compare_five_windows(
        self,
        parent_id: str,
        candidate_id: str,
        target_shape_ids: Sequence[str],
        work_dir: Path,
    ) -> list[dict[str, Any]]:
        self.compare_count += 1
        speed_map = self._speedups.pop(0) if self._speedups else {sid: 1.15 for sid in target_shape_ids}
        labels = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")
        runs: list[dict[str, Any]] = []
        for idx, label in enumerate(labels):
            is_aa = idx < 2
            shapes_summary = {}
            for sid in target_shape_ids:
                sp = 1.002 if is_aa else float(speed_map.get(sid, 1.0))
                shapes_summary[sid] = {
                    "speedup": sp,
                    "reference": {"relative_iqr": 0.015, "median_us": 100.0},
                    "candidate": {"relative_iqr": 0.015, "median_us": round(100.0 / max(1e-6, sp), 3)},
                }
            tag = f"{parent_id}:{candidate_id}:{self.compare_count}:{label}".encode("utf-8")
            runs.append({
                "label": label,
                "report": {"sha256": hashlib.sha256(tag).hexdigest()},
                "summary": {"shapes": shapes_summary},
            })
        return runs

    def collect_triple_pmc(
        self,
        candidate_id: str,
        anchor_shape_id: str,
        work_dir: Path,
    ) -> dict[str, Any] | None:
        if self._pmcs:
            return self._pmcs.pop(0)
        return {
            "kernels": [{
                "kernel_name": f"sim_{candidate_id[:8]}",
                "kernel_time_us": 82.0,
                "grid_blocks": 128,
                "workgroup_size": 256,
                "l1_active_pct": 62.5,
                "l1_stall_pct": 14.0,
                "l2_hit_pct": 78.4,
                "l2_read_kb": 1024.0,
                "l2_read_amplification": 1.15,
                "l2_write_kb": 128.0,
                "l2_write_amplification": 1.0,
            }],
            "dynamic_unknown": {
                "measured_occupancy": None,
                "measured_dram_bytes": None,
                "per_reason_stall_breakdown": None,
            },
        }


def _default_cases_from_shapes(abi, shapes: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for row in shapes:
        dims = [int(v) for v in row["values"]]
        key = "x".join(str(v) for v in dims)
        io = [[dims, arg.dtype] for arg in abi.args]
        cases[key] = {"key": key, "shape_id": row["shape_id"], "shape": dims, "io": io}
    return cases


def _default_g0_graphs(cases: Mapping[str, Mapping[str, Any]], g0_id: str) -> dict[str, dict[str, Any]]:
    import base64

    graphs: dict[str, dict[str, Any]] = {}
    for key, row in cases.items():
        elf = make_synthetic_amdgpu_elf(f"g0:{g0_id}:{key}".encode("utf-8"))
        graphs[key] = {
            "binaries": [base64.b64encode(elf).decode("ascii")],
            "calls": [{
                "binary": 0,
                "symbol": "g0_frozen_kernel",
                "args": list(range(len(row["io"]))),
                "grid": [16, 1, 1],
                "block": [128, 1, 1],
                "shared": 0,
            }],
            "workspace": [],
        }
    return graphs


def _build_scoreboard(
    portfolio: MultiShapePortfolio,
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    initial_metrics: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    board: dict[str, Any] = {}
    for rid, rows in grouped.items():
        var = portfolio.variants.get(rid)
        board[rid] = {
            "regime_id": rid,
            "skip_default_search": bool(rows[0].get("skip_default_search", False)),
            "bottleneck_prior": rows[0].get("bottleneck_prior", ""),
            "variant_source": "G0" if var is None else f"hip_round_{var.round_index}:{var.primitive_id}",
            "shapes": [
                {
                    "shape_id": r["shape_id"],
                    "values": r["values"],
                    **(dict(initial_metrics[r["shape_id"]]) if initial_metrics and r["shape_id"] in initial_metrics else {}),
                }
                for r in rows
            ],
        }
    return board


def run_hip_multishape_campaign(
    *,
    task_key: str,
    out_dir: Path,
    dispatcher: RoleDispatcher,
    evaluator: EvaluatorBackend,
    compiler: HIPCompilerBackend | None = None,
    arm: str = "full_isa_pmc",
    max_rounds: int = 3,
    max_repairs_per_round: int = 2,
    shape_spec: str | Path | None = None,
    archive_path: Path | str = DEFAULT_FREEZE_ARCHIVE,
    store_root: Path | None = None,
    g0_graphs: Mapping[str, Mapping[str, Any]] | None = None,
    initial_hip_by_regime: Mapping[str, str] | None = None,
    initial_isa_by_regime: Mapping[str, Mapping[str, Any]] | None = None,
    initial_pmc_by_regime: Mapping[str, Mapping[str, Any]] | None = None,
    initial_metrics: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    """Execute a bounded multi-shape native HIP optimization campaign with full audit receipts."""
    if arm not in ARMS:
        raise ValueError(f"unsupported ablation arm: {arm!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_hip_regime_config()
    portfolio = initialize_portfolio_from_frozen_g0(task_key, shape_spec=shape_spec, archive_path=archive_path)
    loaded_spec = load_shape_spec(shape_spec)
    shapes = task_shapes(task_key, spec=loaded_spec)
    shape_by_id = {r["shape_id"]: r for r in shapes}
    cases = _default_cases_from_shapes(portfolio.abi, shapes)
    base_g0_graphs = dict(g0_graphs) if g0_graphs is not None else _default_g0_graphs(cases, portfolio.g0_candidate_id)

    store = CandidateStore(store_root if store_root is not None else out_dir / "candidates")
    root_bundle = register_portfolio_bundle(store, portfolio, shape_spec=shape_spec)
    current_candidate_id = root_bundle.id
    current_pkg, current_isa = export_portfolio_device_package(
        portfolio,
        cases,
        base_g0_graphs,
        out_dir / "round-0-compile",
        compiler=compiler if compiler is not None else MockHipccBackend(),
        candidate_manifest_sha256=root_bundle.manifest_sha256,
    )
    current_graphs_by_sid = {row["shape_id"]: current_pkg["cases"][k]["graph"] for k, row in cases.items()}
    parent_pmc_by_regime: dict[str, dict[str, Any] | None] = {
        rid: dict(v) for rid, v in (initial_pmc_by_regime or {}).items()
    }
    parent_isa_by_regime: dict[str, dict[str, Any] | None] = {
        **{rid: dict(v) for rid, v in (initial_isa_by_regime or {}).items()},
        **dict(current_isa),
    }
    hip_seed_map = dict(initial_hip_by_regime or {})
    live_metrics: dict[str, dict[str, Any]] = {
        sid: dict(m) for sid, m in (initial_metrics or {}).items()
    }

    plan_doc = {
        "schema_version": 1,
        "task_key": task_key,
        "task_hash": portfolio.task_hash,
        "shape_spec_version": portfolio.shape_spec_version,
        "g0_candidate_id": portfolio.g0_candidate_id,
        "root_bundle_id": root_bundle.id,
        "arm": arm,
        "max_rounds": max_rounds,
        "max_repairs_per_round": max_repairs_per_round,
        "hardware_microarch_sha256": hashlib.sha256(
            json.dumps(cfg["hardware_microarch"], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "formal_performance_eligible": False,
    }
    _write_json(out_dir / "campaign_plan.json", plan_doc)

    history: list[dict[str, Any]] = []
    cost_ledger = {
        "total_requests": 0,
        "judge_requests": 0,
        "coder_requests": 0,
        "debugger_requests": 0,
        "single_agent_requests": 0,
        "total_tokens": 0,
        "compiles": 0,
        "evaluations": 0,
    }
    last_diff: dict[str, Any] | None = None

    for round_idx in range(1, max_rounds + 1):
        round_dir = out_dir / f"round-{round_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        grouped = partition_task_shapes(task_key, shapes, custom_splits=portfolio.custom_splits, config=cfg)
        scoreboard = _build_scoreboard(portfolio, grouped, initial_metrics=live_metrics)

        if arm == "single_agent":
            sa_payload = build_single_agent_payload(
                task_key=task_key,
                abi=portfolio.abi,
                scoreboard=scoreboard,
                isa_report=dict(parent_isa_by_regime) if parent_isa_by_regime else None,
                pmc_diff=last_diff,
                history=history,
                current_hip_by_regime={
                    rid: (portfolio.variants[rid].hip_source if rid in portfolio.variants else hip_seed_map.get(rid, "// G0 fallback"))
                    for rid in grouped
                },
                round_index=round_idx,
                max_rounds=max_rounds,
                config=cfg,
            )
            try:
                sa_reply, sa_usage = dispatcher.invoke(
                    "single_agent", SINGLE_AGENT_SYSTEM, sa_payload, SINGLE_AGENT_SCHEMA, round_dir / "single_agent", timeout_seconds
                )
            except ValueError as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["single_agent_requests"] += 1
                record = {"round": round_idx, "gate_outcome": "model_output_truncated", "error": str(exc)}
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["single_agent_requests"] += 1
            cost_ledger["total_tokens"] += int(sa_usage.get("total_tokens", 0))
            if sa_reply["action"] == "stop":
                history.append({"round": round_idx, "gate_outcome": "stopped_by_agent"})
                break
            target_regime = sa_reply["target_regime_id"]
            primitive_id = sa_reply["primitive_id"]
            prescription = {"target_regime_id": target_regime, "primitive_id": primitive_id, "split_rule": None}
            proposal = {
                "symbol": sa_reply["symbol"],
                "hip_source": sa_reply["hip_source"],
                "launch_spec": sa_reply["launch_spec"],
                "change_summary": sa_reply.get("hypothesis", ""),
            }
        else:
            active_isa = dict(parent_isa_by_regime) if parent_isa_by_regime else None
            judge_payload = build_judge_payload(
                arm=arm,
                task_key=task_key,
                abi=portfolio.abi,
                scoreboard=scoreboard,
                isa_report=active_isa,
                pmc_diff=last_diff,
                history=history,
                round_index=round_idx,
                max_rounds=max_rounds,
                config=cfg,
            )
            try:
                prescription, j_usage = dispatcher.invoke(
                    "judge", JUDGE_SYSTEM, judge_payload, JUDGE_SCHEMA, round_dir / "judge", timeout_seconds
                )
            except ValueError as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["judge_requests"] += 1
                record = {"round": round_idx, "gate_outcome": "model_output_truncated", "error": str(exc)}
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["judge_requests"] += 1
            cost_ledger["total_tokens"] += int(j_usage.get("total_tokens", 0))
            if prescription["action"] == "stop":
                history.append({"round": round_idx, "gate_outcome": "stopped_by_judge"})
                break
            target_regime = prescription["target_regime_id"]
            primitive_id = prescription["primitive_id"]
            raw_split = prescription.get("split_rule")
            extra_splits = [raw_split] if (isinstance(raw_split, Mapping) and raw_split.get("parent_regime")) else []
            if extra_splits:
                grouped = partition_task_shapes(
                    task_key, shapes, custom_splits=[*portfolio.custom_splits, *extra_splits], config=cfg
                )
            regime_rows = grouped.get(target_regime, [])
            cur_hip = (
                portfolio.variants[target_regime].hip_source
                if target_regime in portfolio.variants
                else hip_seed_map.get(target_regime, "// G0 fallback")
            )
            coder_payload = build_coder_payload(
                task_key=task_key,
                abi=portfolio.abi,
                regime_id=target_regime,
                regime_shapes=regime_rows,
                current_hip_source=cur_hip,
                prescription=prescription,
            )
            try:
                proposal, c_usage = dispatcher.invoke(
                    "coder", CODER_SYSTEM, coder_payload, CODER_SCHEMA, round_dir / "coder", timeout_seconds
                )
            except ValueError as exc:
                cost_ledger["total_requests"] += 1
                cost_ledger["coder_requests"] += 1
                record = {
                    "round": round_idx,
                    "target_regime_id": target_regime,
                    "primitive_id": primitive_id,
                    "gate_outcome": "model_output_truncated",
                    "error": str(exc),
                }
                history.append(record)
                _write_json(round_dir / "turn.json", record)
                continue
            cost_ledger["total_requests"] += 1
            cost_ledger["coder_requests"] += 1
            cost_ledger["total_tokens"] += int(c_usage.get("total_tokens", 0))

        raw_split = prescription.get("split_rule")
        extra_splits = [raw_split] if (isinstance(raw_split, Mapping) and raw_split.get("parent_regime")) else []
        eff_splits = [*portfolio.custom_splits, *extra_splits]
        grouped = partition_task_shapes(task_key, shapes, custom_splits=eff_splits, config=cfg)
        regime_rows = grouped.get(target_regime, [])
        target_sids = [r["shape_id"] for r in regime_rows]
        untouched_sids = [r["shape_id"] for r in shapes if r["shape_id"] not in set(target_sids)]

        # Verification + On-Demand Isolated Debugger Repair Sub-loop (Gate 0 -> Gate 1 -> Gate 2)
        verified_bundle = None
        verified_pkg = None
        verified_isa: dict[str, Any] = {}
        verified_eval = None
        verified_variant = None
        verified_portfolio = None
        last_failure: dict[str, Any] | None = None
        repairs_used = 0

        for attempt_idx in range(1 + max_repairs_per_round):
            launch_spec = HIPLaunchSpec.from_dict(proposal["launch_spec"])
            variant = HIPRegimeVariant(
                regime_id=target_regime,
                hip_source=proposal["hip_source"],
                launch_spec=launch_spec,
                primitive_id=primitive_id,
                parent_regime_source=current_candidate_id,
                round_index=round_idx,
            )
            # Gate 0: Static gfx936 dialect + ABI + multi-shape preflight
            gate0 = preflight_hip_variant(portfolio.abi, variant, regime_rows, custom_splits=eff_splits)
            if not gate0.passed:
                last_failure = {"stage": "gate0_preflight", "errors": gate0.errors}
            else:
                # Gate 1: Multi-shape HCU_DEVICE_PACKAGE compile + ISA analysis
                cand_portfolio = portfolio.with_variant(variant, extra_splits=extra_splits)
                cand_bundle = register_portfolio_bundle(store, cand_portfolio, shape_spec=shape_spec)
                cost_ledger["compiles"] += 1
                try:
                    cand_pkg, cand_isa = export_portfolio_device_package(
                        cand_portfolio,
                        cases,
                        base_g0_graphs,
                        round_dir / f"compile-attempt-{attempt_idx}",
                        compiler=compiler if compiler is not None else MockHipccBackend(),
                        include_dirs=[cand_bundle.directory / "source/include"],
                        candidate_manifest_sha256=cand_bundle.manifest_sha256,
                    )
                except Exception as exc:
                    last_failure = {"stage": "gate1_compile", "error": str(exc)}
                else:
                    # Gate 2: Full multi-shape correctness & lifecycle check
                    cost_ledger["evaluations"] += 1
                    eval_report = evaluator.evaluate_all_shapes(cand_bundle.id, cand_pkg, round_dir / f"eval-{attempt_idx}")
                    if eval_report.get("status") != "provisional_pass":
                        from optimization.hip_live_runner import summarize_eval_failure

                        compact_diag = (
                            eval_report
                            if "failed_cases" in eval_report
                            else summarize_eval_failure(eval_report)
                        )
                        last_failure = {"stage": "gate2_correctness", "report": compact_diag}
                    else:
                        verified_bundle = cand_bundle
                        verified_pkg = cand_pkg
                        verified_isa = cand_isa
                        verified_eval = eval_report
                        verified_variant = variant
                        verified_portfolio = cand_portfolio
                        last_failure = None
                        break

            # On-demand isolated Debugger repair (not invoked if budget exhausted or single_agent arm)
            if attempt_idx < max_repairs_per_round and arm != "single_agent":
                repairs_used += 1
                dbg_payload = build_debugger_payload(
                    task_key=task_key,
                    abi=portfolio.abi,
                    regime_id=target_regime,
                    failed_stage=last_failure["stage"],
                    failure_diagnostic=last_failure,
                    failing_hip_source=proposal["hip_source"],
                    failing_launch_spec=proposal["launch_spec"],
                    repair_attempt=repairs_used,
                )
                try:
                    repaired, d_usage = dispatcher.invoke(
                        "debugger",
                        DEBUGGER_SYSTEM,
                        dbg_payload,
                        DEBUGGER_SCHEMA,
                        round_dir / f"repair-{repairs_used}",
                        timeout_seconds,
                    )
                except ValueError as exc:
                    cost_ledger["total_requests"] += 1
                    cost_ledger["debugger_requests"] += 1
                    last_failure = {"stage": "debugger_truncated", "error": str(exc)}
                    break
                cost_ledger["total_requests"] += 1
                cost_ledger["debugger_requests"] += 1
                cost_ledger["total_tokens"] += int(d_usage.get("total_tokens", 0))
                proposal = {
                    "symbol": repaired["symbol"],
                    "hip_source": repaired["hip_source"],
                    "launch_spec": repaired["launch_spec"],
                    "change_summary": repaired.get("root_cause", ""),
                }
            else:
                break

        if verified_bundle is None or verified_pkg is None or verified_portfolio is None or verified_eval is None:
            record = {
                "round": round_idx,
                "target_regime_id": target_regime,
                "primitive_id": primitive_id,
                "repairs_used": repairs_used,
                "gate_outcome": last_failure["stage"] if last_failure else "failed",
            }
            history.append(record)
            _write_json(round_dir / "turn.json", record)
            continue

        # Gate 3: Same-card 2 A/A + 3 A/B paired timing + differential Triple-PMC
        paired_runs = evaluator.compare_five_windows(
            current_candidate_id, verified_bundle.id, target_sids, round_dir / "compare"
        )
        cand_graphs_by_sid = {row["shape_id"]: verified_pkg["cases"][k]["graph"] for k, row in cases.items()}
        gate3 = evaluate_multishape_candidate(
            portfolio=verified_portfolio,
            target_regime_id=target_regime,
            target_shape_ids=target_sids,
            untouched_shape_ids=untouched_sids,
            baseline_graphs=current_graphs_by_sid,
            candidate_graphs=cand_graphs_by_sid,
            eval_report=verified_eval,
            paired_runs=paired_runs,
            shape_meta=shape_by_id,
        )

        anchor_sid = target_sids[0] if target_sids else ""
        cand_pmc = evaluator.collect_triple_pmc(verified_bundle.id, anchor_sid, round_dir / "pmc") if anchor_sid else None
        diff_card = build_parent_candidate_diff(
            parent_isa_by_regime.get(target_regime),
            verified_isa.get(target_regime),
            parent_pmc_by_regime.get(target_regime),
            cand_pmc,
            paired_speedups=gate3.get("min_speedups"),
        )
        last_diff = diff_card

        if gate3["decision"] == "promote_regime":
            portfolio = verified_portfolio
            current_candidate_id = verified_bundle.id
            current_graphs_by_sid = cand_graphs_by_sid
            parent_isa_by_regime[target_regime] = verified_isa.get(target_regime)
            parent_pmc_by_regime[target_regime] = cand_pmc
            last_ab_shapes = paired_runs[-1].get("summary", {}).get("shapes", {}) if paired_runs else {}
            for sid in target_sids:
                prev = dict(live_metrics.get(sid, {}))
                sp = gate3.get("min_speedups", {}).get(sid)
                if sp is not None:
                    prev["vs_g0_speedup"] = round(float(prev.get("vs_g0_speedup", 1.0)) * float(sp), 4)
                    if prev.get("vs_pytorch_speedup") is not None:
                        prev["vs_pytorch_speedup"] = round(float(prev["vs_pytorch_speedup"]) * float(sp), 4)
                cand_med = (last_ab_shapes.get(sid) or {}).get("candidate", {}).get("median_us")
                if cand_med is not None:
                    prev["current_median_us"] = round(float(cand_med), 3)
                live_metrics[sid] = prev

        turn_record = {
            "round": round_idx,
            "target_regime_id": target_regime,
            "primitive_id": primitive_id,
            "candidate_id": verified_bundle.id,
            "repairs_used": repairs_used,
            "gate_outcome": gate3["decision"],
            "regime_geomean_min": gate3.get("regime_geomean_min"),
            "min_speedups": gate3.get("min_speedups"),
            "suggested_split": gate3.get("suggested_split"),
            "evidence_diff": diff_card,
        }
        history.append(turn_record)
        _write_json(round_dir / "turn.json", turn_record)

    trajectory = {
        "schema_version": 1,
        "plan": plan_doc,
        "final_candidate_id": current_candidate_id,
        "portfolio": portfolio.to_summary_dict(),
        "history": history,
        "cost_ledger": cost_ledger,
    }
    _write_json(out_dir / "trajectory.json", trajectory)
    return trajectory


def _cmd_inspect_regimes(args: argparse.Namespace) -> int:
    cfg = load_hip_regime_config()
    spec = load_shape_spec(args.shape_spec)
    tasks = list(cfg["task_family_map"]) if args.task == "all" else [args.task]
    for tk in tasks:
        portfolio = initialize_portfolio_from_frozen_g0(tk, shape_spec=args.shape_spec)
        grouped = partition_task_shapes(tk, task_shapes(tk, spec=spec), config=cfg)
        print(f"=== {tk} | family={cfg['task_family_map'][tk]} | frozen_g0={portfolio.g0_candidate_id[:12]} ===")
        for rid, rows in grouped.items():
            slist = ", ".join(f"{r['shape_id']}({'x'.join(map(str, r['values']))})" for r in rows)
            skip = " [skip_floor]" if rows[0]["skip_default_search"] else ""
            print(f"  {rid:20s}{skip}: {slist}")
    return 0


def _cmd_extract_seeds(args: argparse.Namespace) -> int:
    cfg = load_hip_regime_config()
    spec = load_shape_spec(args.shape_spec)
    tasks = list(cfg["task_family_map"]) if args.task == "all" else [args.task]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for tk in tasks:
        portfolio = initialize_portfolio_from_frozen_g0(tk, shape_spec=args.shape_spec)
        t_dir = out_root / tk
        t_dir.mkdir(parents=True, exist_ok=True)
        files = synthesize_candidate_files(portfolio)
        for rel, data in files.items():
            dest = t_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        _write_json(t_dir / "portfolio_summary.json", portfolio.to_summary_dict())
        if args.live_compile:
            dims_list = [r["values"] for r in task_shapes(tk, spec=spec)]
            extract_live_g0_hip_artifacts(tk, dims_list, {"block": 256, "threads": 128}, t_dir / "live_g0_hip")
        print(f"extracted {tk}: g0={portfolio.g0_candidate_id[:12]} -> {t_dir}")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    spec = load_shape_spec(args.shape_spec)
    abi = build_task_abi_contract(args.task, shape_spec=args.shape_spec)
    grouped = partition_task_shapes(args.task, task_shapes(args.task, spec=spec))
    regime_rows = grouped.get(args.regime, [])
    hip_source = Path(args.hip_file).read_text(encoding="utf-8")
    launch_spec = HIPLaunchSpec.from_dict(json.loads(Path(args.launch_json).read_text(encoding="utf-8")))
    variant = HIPRegimeVariant(
        regime_id=args.regime,
        hip_source=hip_source,
        launch_spec=launch_spec,
        primitive_id="cli_preflight",
    )
    report = preflight_hip_variant(abi, variant, regime_rows)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    from agent.hip_roles import LiveModelRoleDispatcher
    from analysis.hip_multishape_audit import audit_hip_campaign
    from optimization.candidates import STORE
    from optimization.hip_compiler import DTKHipccBackend
    from optimization.hip_live_runner import (
        LiveBW1000EvaluatorBackend,
        admit_bw1000_compute_card,
        bootstrap_live_g0_context,
    )

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    model_cfg = dict(cfg_raw.get("model", cfg_raw))
    if args.model_url:
        model_cfg["base_url"] = args.model_url
    if getattr(args, "max_tokens", None):
        model_cfg["max_tokens"] = int(args.max_tokens)
    cpu_affinity = (
        [int(c.strip()) for c in str(args.cpu_affinity).split(",") if c.strip()]
        if getattr(args, "cpu_affinity", None)
        else ((cfg_raw.get("runtime") or {}).get("cpu_affinity") or [16])
    )

    selected_card, bound_env = admit_bw1000_compute_card(
        out_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=args.task,
        selected_card=selected_card,
        env=bound_env,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        cpu_affinity=cpu_affinity,
    )
    boot = bootstrap_live_g0_context(
        task_key=args.task,
        out_dir=out_dir,
        evaluator=evaluator,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
    )
    dispatcher = LiveModelRoleDispatcher(model_cfg)
    trajectory = run_hip_multishape_campaign(
        task_key=args.task,
        out_dir=out_dir,
        dispatcher=dispatcher,
        evaluator=evaluator,
        compiler=DTKHipccBackend(),
        arm=args.arm,
        max_rounds=args.rounds,
        max_repairs_per_round=args.max_repairs,
        shape_spec=args.shape_spec,
        store_root=STORE,
        g0_graphs=boot["g0_graphs"],
        initial_hip_by_regime=boot["initial_hip_by_regime"],
        initial_isa_by_regime=boot["initial_isa_by_regime"],
        initial_pmc_by_regime=boot.get("initial_pmc_by_regime"),
        initial_metrics=boot["initial_metrics"],
        timeout_seconds=float(model_cfg.get("timeout_seconds", 300)),
    )
    if trajectory["final_candidate_id"] != trajectory["plan"]["root_bundle_id"]:
        final_eval = evaluator.measure_final_portfolio(
            trajectory["final_candidate_id"],
            out_dir / "final-full-eval",
        )
        trajectory["final_full_eval"] = final_eval
        _write_json(out_dir / "trajectory.json", trajectory)

    audit = audit_hip_campaign(out_dir)
    _write_json(out_dir / "audit_report.json", audit)
    print(json.dumps({
        "task_key": args.task,
        "arm": args.arm,
        "device_index": selected_card["runtime_index"],
        "device_pci": selected_card["pci_bus_id"],
        "root_bundle_id": trajectory["plan"]["root_bundle_id"],
        "final_candidate_id": trajectory["final_candidate_id"],
        "rounds_executed": len(trajectory["history"]),
        "audit_passed": audit["passed"],
        "out_dir": str(out_dir),
    }, indent=2, ensure_ascii=False))
    return 0 if audit["passed"] else 1


def _cmd_ablate(args: argparse.Namespace) -> int:
    from agent.hip_roles import LiveModelRoleDispatcher
    from analysis.hip_multishape_audit import (
        audit_hip_campaign,
        render_ablation_markdown,
        summarize_ablation_suite,
    )
    from optimization.candidates import STORE
    from optimization.hip_compiler import DTKHipccBackend
    from optimization.hip_live_runner import (
        LiveBW1000EvaluatorBackend,
        admit_bw1000_compute_card,
        bootstrap_live_g0_context,
    )

    suite_dir = Path(args.out).resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unsupported ablation arm in --arms: {a!r}")

    cfg_raw = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    model_cfg = dict(cfg_raw.get("model", cfg_raw))
    if args.model_url:
        model_cfg["base_url"] = args.model_url
    if getattr(args, "max_tokens", None):
        model_cfg["max_tokens"] = int(args.max_tokens)
    cpu_affinity = (
        [int(c.strip()) for c in str(args.cpu_affinity).split(",") if c.strip()]
        if getattr(args, "cpu_affinity", None)
        else ((cfg_raw.get("runtime") or {}).get("cpu_affinity") or [16])
    )

    selected_card, bound_env = admit_bw1000_compute_card(
        suite_dir / "device-selection.json",
        preferred_card=args.card,
        min_free_gib=args.min_free_gib,
        max_busy=args.max_busy,
    )
    evaluator = LiveBW1000EvaluatorBackend(
        task_key=args.task,
        selected_card=selected_card,
        env=bound_env,
        shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        cpu_affinity=cpu_affinity,
    )
    boot_summary_path = suite_dir / "shared-round-0" / "round-0-bootstrap.json"
    if boot_summary_path.is_file():
        saved_boot = json.loads(boot_summary_path.read_text(encoding="utf-8"))
        extracted_manifest = json.loads(
            (suite_dir / "shared-round-0" / "round-0-g0-hip" / "extracted_manifest.json").read_text(encoding="utf-8")
        )
        extracted_shapes = extracted_manifest.get("shapes", extracted_manifest)
        g0_graphs = {k: info["graph"] for k, info in extracted_shapes.items()}
        grouped = partition_task_shapes(
            args.task,
            task_shapes(args.task, spec=load_shape_spec(args.shape_spec)),
            config=load_hip_regime_config(),
        )
        initial_hip_by_regime = {}
        for rid, rows in grouped.items():
            anchor = rows[0]
            akey = "x".join(str(int(v)) for v in anchor["values"])
            hf = Path(extracted_shapes[akey]["hip_file"])
            if hf.is_file():
                initial_hip_by_regime[rid] = (
                    f"// Anchor G0 TileLang-lowered HIP for regime={rid} shape={anchor['shape_id']}({akey}).\n"
                    + hf.read_text(encoding="utf-8")
                )
        evaluator.register_eval_report(saved_boot["root_bundle_id"], Path(saved_boot["baseline_report_path"]))
        boot = {
            "root_bundle_id": saved_boot["root_bundle_id"],
            "g0_graphs": g0_graphs,
            "initial_hip_by_regime": initial_hip_by_regime,
            "initial_isa_by_regime": saved_boot.get("initial_isa_by_regime") or {},
            "initial_pmc_by_regime": saved_boot.get("initial_pmc_by_regime") or {},
            "initial_metrics": saved_boot.get("initial_metrics") or {},
            "baseline_report_path": Path(saved_boot["baseline_report_path"]),
        }
    else:
        boot = bootstrap_live_g0_context(
            task_key=args.task,
            out_dir=suite_dir / "shared-round-0",
            evaluator=evaluator,
            shape_spec=args.shape_spec or "configs/thesis_dev_v2_shapes.json",
        )

    for arm in arms:
        arm_dir = suite_dir / arm
        if (arm_dir / "audit_report.json").is_file() and (arm_dir / "trajectory.json").is_file():
            existing_audit = json.loads((arm_dir / "audit_report.json").read_text(encoding="utf-8"))
            if existing_audit.get("passed"):
                continue
        if arm_dir.is_dir():
            import shutil
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)
        dispatcher = LiveModelRoleDispatcher(model_cfg)
        trajectory = run_hip_multishape_campaign(
            task_key=args.task,
            out_dir=arm_dir,
            dispatcher=dispatcher,
            evaluator=evaluator,
            compiler=DTKHipccBackend(),
            arm=arm,
            max_rounds=args.rounds,
            max_repairs_per_round=args.max_repairs,
            shape_spec=args.shape_spec,
            store_root=STORE,
            g0_graphs=boot["g0_graphs"],
            initial_hip_by_regime=boot["initial_hip_by_regime"],
            initial_isa_by_regime=boot["initial_isa_by_regime"],
            initial_pmc_by_regime=boot.get("initial_pmc_by_regime"),
            initial_metrics=boot["initial_metrics"],
            timeout_seconds=float(model_cfg.get("timeout_seconds", 300)),
        )
        if trajectory["final_candidate_id"] != trajectory["plan"]["root_bundle_id"]:
            final_eval = evaluator.measure_final_portfolio(
                trajectory["final_candidate_id"],
                arm_dir / "final-full-eval",
            )
            trajectory["final_full_eval"] = final_eval
            _write_json(arm_dir / "trajectory.json", trajectory)
        arm_audit = audit_hip_campaign(arm_dir)
        _write_json(arm_dir / "audit_report.json", arm_audit)

    summary = summarize_ablation_suite(suite_dir, arms=arms)
    _write_json(suite_dir / "ablation_summary.json", summary)
    md = render_ablation_markdown(summary)
    (suite_dir / "ablation_summary.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0 if summary["all_audits_passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BW1000 multi-shape native HIP Agent optimization CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect-regimes", help="Inspect geometric shape regimes and 2b1d4ef G0 anchor.")
    p_insp.add_argument("--task", required=True)
    p_insp.add_argument("--shape-spec", default=None)
    p_insp.set_defaults(func=_cmd_inspect_regimes)

    p_ext = sub.add_parser("extract-seeds", help="Extract frozen 2b1d4ef G0 portfolios (and live HIP on BW1000).")
    p_ext.add_argument("--task", required=True)
    p_ext.add_argument("--out", required=True)
    p_ext.add_argument("--shape-spec", default=None)
    p_ext.add_argument("--live-compile", action="store_true")
    p_ext.set_defaults(func=_cmd_extract_seeds)

    p_pre = sub.add_parser("preflight", help="Run Gate 0 static gfx936/ABI/multi-shape preflight.")
    p_pre.add_argument("--task", required=True)
    p_pre.add_argument("--regime", required=True)
    p_pre.add_argument("--hip-file", required=True)
    p_pre.add_argument("--launch-json", required=True)
    p_pre.add_argument("--shape-spec", default=None)
    p_pre.set_defaults(func=_cmd_preflight)

    p_run = sub.add_parser("run", help="Run live BW1000 multi-shape native HIP optimization (Cards 4-7 only).")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--arm", choices=ARMS, default="full_isa_pmc")
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--max-repairs", type=int, default=2)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--card", type=int, default=6, help="Preferred compute card strictly in {4,5,6,7}.")
    p_run.add_argument("--cpu-affinity", default=None, help="Optional comma-separated CPU core IDs for taskset.")
    p_run.add_argument("--min-free-gib", type=int, default=40)
    p_run.add_argument("--max-busy", type=int, default=10)
    p_run.add_argument("--shape-spec", default=None)
    p_run.add_argument("--model-config", default="configs/source_optimization.json")
    p_run.add_argument("--model-url", default="http://127.0.0.1:8003/v1")
    p_run.add_argument("--max-tokens", type=int, default=12288)
    p_run.set_defaults(func=_cmd_run)

    p_abl = sub.add_parser("ablate", help="Run same-card equal-budget 4-arm ablation suite (Cards 4-7 only).")
    p_abl.add_argument("--task", required=True)
    p_abl.add_argument("--arms", default=",".join(ARMS))
    p_abl.add_argument("--rounds", type=int, default=2)
    p_abl.add_argument("--max-repairs", type=int, default=2)
    p_abl.add_argument("--out", required=True)
    p_abl.add_argument("--card", type=int, default=7, help="Preferred compute card strictly in {4,5,6,7}.")
    p_abl.add_argument("--cpu-affinity", default=None)
    p_abl.add_argument("--min-free-gib", type=int, default=40)
    p_abl.add_argument("--max-busy", type=int, default=10)
    p_abl.add_argument("--shape-spec", default=None)
    p_abl.add_argument("--model-config", default="configs/source_optimization.json")
    p_abl.add_argument("--model-url", default="http://127.0.0.1:8003/v1")
    p_abl.add_argument("--max-tokens", type=int, default=12288)
    p_abl.set_defaults(func=_cmd_ablate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
