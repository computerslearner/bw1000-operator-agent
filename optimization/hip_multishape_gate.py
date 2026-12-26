"""Multi-shape zero-regression promotion gate and intra-regime geometric split detector."""
from __future__ import annotations

import math
from statistics import geometric_mean
from typing import Any, Mapping, Sequence

from optimization.hip_multishape import MultiShapePortfolio, shape_symbol_map
from optimization.shape_gates import assess_windows


def _suggest_monotonic_split(
    portfolio: MultiShapePortfolio,
    target_regime_id: str,
    shape_meta: Mapping[str, Mapping[str, Any]],
    gain_ids: Sequence[str],
    loss_ids: Sequence[str],
) -> dict[str, Any] | None:
    """Find a clean monotonic geometric inequality separating gain_ids from loss_ids."""
    axes = list(portfolio.abi.axes) + ["NUMEL"]
    for axis in axes:
        gain_vals = [shape_symbol_map(portfolio.abi.axes, shape_meta[s]["values"])[axis] for s in gain_ids]
        loss_vals = [shape_symbol_map(portfolio.abi.axes, shape_meta[s]["values"])[axis] for s in loss_ids]
        if min(gain_vals) > max(loss_vals):
            return {
                "parent_regime": target_regime_id,
                "child_regime": f"{target_regime_id}_{axis.lower()}_high",
                "expr": axis,
                "op": ">=",
                "threshold": int(min(gain_vals)),
                "gain_shapes": list(gain_ids),
                "loss_shapes": list(loss_ids),
            }
        if max(gain_vals) < min(loss_vals):
            return {
                "parent_regime": target_regime_id,
                "child_regime": f"{target_regime_id}_{axis.lower()}_low",
                "expr": axis,
                "op": "<=",
                "threshold": int(max(gain_vals)),
                "gain_shapes": list(gain_ids),
                "loss_shapes": list(loss_ids),
            }
    return None


def evaluate_multishape_candidate(
    *,
    portfolio: MultiShapePortfolio,
    target_regime_id: str,
    target_shape_ids: Sequence[str],
    untouched_shape_ids: Sequence[str],
    baseline_graphs: Mapping[str, Any],
    candidate_graphs: Mapping[str, Any],
    eval_report: Mapping[str, Any],
    paired_runs: Sequence[Mapping[str, Any]],
    shape_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-shape regime candidate with strict zero-regression & scope invariance."""
    if eval_report.get("status") != "provisional_pass":
        failed_cases = [
            c.get("case_id", c.get("shape_id"))
            for c in eval_report.get("correctness", {}).get("cases", [])
            if c.get("status") != "provisional_pass"
        ]
        return {
            "decision": "reject_correctness",
            "target_regime_id": target_regime_id,
            "failed_cases": failed_cases,
            "reason": "runner.evaluate correctness or lifecycle check failed",
        }
    cases = eval_report.get("correctness", {}).get("cases", [])
    if any(c.get("status") != "provisional_pass" for c in cases):
        failed_cases = [c.get("case_id", c.get("shape_id")) for c in cases if c.get("status") != "provisional_pass"]
        return {
            "decision": "reject_correctness",
            "target_regime_id": target_regime_id,
            "failed_cases": failed_cases,
            "reason": "one or more correctness cases did not pass",
        }

    for sid in untouched_shape_ids:
        if baseline_graphs.get(sid) != candidate_graphs.get(sid):
            raise ValueError(f"scope violation: untouched regime graph mutated for shape {sid!r}")

    assessment = assess_windows(paired_runs, target_shape_ids)
    shapes_result = assessment["shapes"]

    statuses = {sid: shapes_result[sid]["status"] for sid in target_shape_ids}
    min_speedups = {sid: min(shapes_result[sid]["speedups"]) for sid in target_shape_ids}
    geomean_min = geometric_mean(list(min_speedups.values())) if min_speedups else 1.0

    gain_ids = [sid for sid, st in statuses.items() if st == "gain"]
    loss_ids = [sid for sid, st in statuses.items() if st == "loss"]
    unstable_ids = [sid for sid, st in statuses.items() if st in ("unstable", "unconfirmed")]

    if unstable_ids:
        return {
            "decision": "reject_unstable",
            "target_regime_id": target_regime_id,
            "statuses": statuses,
            "min_speedups": min_speedups,
            "regime_geomean_min": round(geomean_min, 5),
            "unstable_shapes": unstable_ids,
            "assessment": assessment,
        }

    if gain_ids and loss_ids:
        split_suggestion = (
            _suggest_monotonic_split(portfolio, target_regime_id, shape_meta, gain_ids, loss_ids)
            if shape_meta
            else None
        )
        return {
            "decision": "split_candidate",
            "target_regime_id": target_regime_id,
            "statuses": statuses,
            "min_speedups": min_speedups,
            "regime_geomean_min": round(geomean_min, 5),
            "gain_shapes": gain_ids,
            "loss_shapes": loss_ids,
            "suggested_split": split_suggestion,
            "assessment": assessment,
        }

    if gain_ids and not loss_ids and math.isfinite(geomean_min) and geomean_min > 1.0:
        return {
            "decision": "promote_regime",
            "target_regime_id": target_regime_id,
            "statuses": statuses,
            "min_speedups": min_speedups,
            "regime_geomean_min": round(geomean_min, 5),
            "gain_shapes": gain_ids,
            "assessment": assessment,
        }

    return {
        "decision": "reject_no_gain",
        "target_regime_id": target_regime_id,
        "statuses": statuses,
        "min_speedups": min_speedups,
        "regime_geomean_min": round(geomean_min, 5),
        "assessment": assessment,
    }
