"""Anti-noise same-card A/A calibration guard.

Prevents corrupted benchmarks (such as aa_d = 2.439 / gate_g = 7.31 caused by
transient host/GPU interference) from polluting an entire optimization session.
Automatically retries up to `max_attempts` with cooldown sleep; raises
`AAUnsafeError` if the card cannot pass stability checks.
"""
from __future__ import annotations

import time
from typing import Any, Callable


class AAUnsafeError(RuntimeError):
    """Raised when same-card A/A calibration exceeds maximum acceptable drift."""


def compute_aa_metrics(aa_result: dict[str, Any]) -> tuple[float, float]:
    """Compute (aa_d, max_rel_iqr) from a timing worker's A/A output."""
    shapes = aa_result.get("shapes") or {}
    if not shapes:
        raise ValueError("A/A timing result contains no shapes")
    drifts: list[float] = []
    iqrs: list[float] = []
    for s in shapes.values():
        spd = float(s["speedup"])
        if spd <= 0:
            raise ValueError(f"Invalid speedup in A/A result: {spd}")
        drifts.append(max(spd, 1.0 / spd) - 1.0)
        iqrs.append(max(float(s.get("ref_rel_iqr", 0.0)), float(s.get("cand_rel_iqr", 0.0))))
    return max(drifts), max(iqrs)


def run_aa_with_stability_gate(
    measure_fn: Callable[[int], dict[str, Any]],
    *,
    max_aa_d: float = 0.03,
    max_rel_iqr: float = 0.10,
    max_attempts: int = 3,
    cooldown_sec: float = 3.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run same-card A/A calibration with automatic retry on transient noise.

    Args:
        measure_fn: Callable taking `attempt_idx` (1..max_attempts) and returning
            a dict containing `shapes: {sid: {speedup, ref_rel_iqr, cand_rel_iqr, ...}}`.
        max_aa_d: Maximum tolerable A/A drift (default 3%).
        max_rel_iqr: Maximum tolerable relative IQR in A/A (default 10%).
        max_attempts: Maximum calibration attempts before aborting.
        cooldown_sec: Seconds to sleep between retries on noisy environment.
        sleep_fn: Injectable sleep function for deterministic unit testing.

    Returns:
        Dict with `aa_d`, `max_rel_iqr`, `gate_g`, `attempts`, `shapes`, `history`.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    history: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        res = measure_fn(attempt)
        aa_d, rel_iqr = compute_aa_metrics(res)
        ok = (aa_d <= max_aa_d) and (rel_iqr <= max_rel_iqr)
        history.append({
            "attempt": attempt,
            "aa_d": round(aa_d, 6),
            "max_rel_iqr": round(rel_iqr, 6),
            "passed": ok,
        })
        if ok:
            return {
                "aa_d": aa_d,
                "max_rel_iqr": rel_iqr,
                "gate_g": max(0.03, 3.0 * aa_d),
                "attempts": attempt,
                "shapes": res["shapes"],
                "history": history,
            }
        if attempt < max_attempts and cooldown_sec > 0:
            sleep_fn(cooldown_sec)

    raise AAUnsafeError(
        f"Same-card A/A calibration unstable after {max_attempts} attempts "
        f"(limit aa_d<={max_aa_d:.3f}, rel_iqr<={max_rel_iqr:.3f}): history={history}"
    )
