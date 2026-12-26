"""Small, transparent cost model for strategy selection.

This is intentionally a controller-side model.  It never replaces the
same-card benchmark.  Its job is to decide which registered strategy deserves
the next model or device budget and to expose a robust reward instead of a
single noisy speedup number.
"""

from __future__ import annotations

import math
from statistics import fmean
from typing import Any, Mapping, Sequence


VERSION = "strategy-cost-model-v1"


def milestone_reward(*, correctness: str | None, compile_status: str | None,
                     speedup: float | None, target: float | None = None,
                     worst_time_regression: float | None = None) -> int:
    """Return a discrete reward that is stable around timing noise."""
    if correctness not in ("passed", "provisional_pass"):
        return -1
    if compile_status not in (None, "passed"):
        return -1
    # A geomean can hide one badly regressed shape.  Keep the threshold aligned
    # with the existing paired-screen noise budget and let unknown remain
    # unknown instead of inventing a penalty.
    regression = _finite(worst_time_regression)
    if regression is not None and regression > 0.03:
        return -1
    if speedup is None or not math.isfinite(float(speedup)):
        return 0
    speedup = float(speedup)
    target = float(target) if target is not None else None
    if speedup >= (target if target and target > 1 else 1.5):
        return 3
    if speedup >= 1.10:
        return 2
    if speedup >= 1.03:
        return 1
    if speedup < 0.97:
        return -1
    return 0


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _observation_reward(row: Mapping[str, Any], target: float | None) -> int:
    timing = row.get("paired_timing") if isinstance(row, Mapping) else None
    speedup = _finite(timing.get("geomean_speedup")) if isinstance(timing, Mapping) else None
    correctness = row.get("correctness") or row.get("visible", {}).get("correctness")
    compile_status = row.get("compile") or row.get("visible", {}).get("compile")
    return milestone_reward(correctness=correctness, compile_status=compile_status,
                           speedup=speedup, target=target,
                           worst_time_regression=_finite(timing.get("worst_time_regression"))
                           if isinstance(timing, Mapping) else None)


def summarize_history(history: Sequence[Mapping[str, Any]], *, target: float | None = None) -> list[dict[str, Any]]:
    """Extract only safe, model-visible observations from campaign history."""
    result = []
    for event in history:
        if not isinstance(event, Mapping):
            continue
        visible = event.get("visible") if isinstance(event.get("visible"), Mapping) else {}
        timing = visible.get("paired_timing") if isinstance(visible.get("paired_timing"), Mapping) else {}
        speedup = _finite(timing.get("geomean_speedup"))
        worst = _finite(timing.get("worst_time_regression"))
        result.append({
            "candidate_id": event.get("candidate_id"),
            "strategy_id": event.get("strategy_id") or visible.get("strategy_id"),
            "outcome": visible.get("outcome") or event.get("outcome"),
            "speedup": speedup,
            "worst_time_regression": worst,
            "reward": milestone_reward(
                correctness=visible.get("correctness"),
                compile_status=visible.get("compile"),
                speedup=speedup,
                target=target,
                worst_time_regression=worst,
            ),
        })
    return result


def rank_strategies(strategy_space: Mapping[str, Any], observations: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """Rank unseen strategies first, then use a conservative UCB-like score."""
    strategies = strategy_space.get("strategies", ())
    by_id: dict[str, list[int]] = {row.get("id"): [] for row in strategies if isinstance(row, Mapping)}
    for row in observations:
        ident = row.get("strategy_id")
        reward = row.get("reward")
        if ident in by_id and isinstance(reward, int):
            by_id[ident].append(reward)
    total = max(1, sum(len(values) for values in by_id.values()))
    ranked = []
    for row in strategies:
        ident = row["id"]
        rewards = by_id.get(ident, [])
        mean = fmean(rewards) if rewards else 0.0
        # Unseen strategies receive a modest exploration bonus.  The bonus is
        # bounded so a failed strategy cannot be hidden by a large prior.
        bonus = 0.75 if not rewards else 0.35 * math.sqrt(math.log(total + 1) / len(rewards))
        ranked.append({
            "strategy_id": ident,
            "observations": len(rewards),
            "mean_reward": round(mean, 6),
            "exploration_bonus": round(bonus, 6),
            "priority": round(mean + bonus, 6),
        })
    return sorted(ranked, key=lambda item: (-item["priority"], item["strategy_id"]))


def build_cost_context(strategy_space: Mapping[str, Any], history: Sequence[Mapping[str, Any]],
                       *, target: float | None = None) -> dict[str, Any]:
    observations = summarize_history(history, target=target)
    return {
        "version": VERSION,
        "objective": "select the next strategy with correctness first and robust milestone reward",
        "target_speedup": target,
        "observations": observations[-12:],
        "ranking": rank_strategies(strategy_space, observations),
        "rules": [
            "unseen strategies receive one exploration opportunity",
            "compile or correctness failure gets reward -1",
            "speedup in [0.97, 1.03) is treated as noise-level progress",
            "same-card complete-call pair remains the final acceptance gate",
        ],
    }

