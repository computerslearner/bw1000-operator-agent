"""Small, deterministic contracts for deliberately different G0 algorithm families.

The contracts describe observable algorithm markers and selection policy. They do
not execute generated code and therefore remain usable on the Windows control
machine as well as on the HCU server.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Iterable, Mapping


FAMILY_CONTRACTS = {
    "scalar_fma": {
        "operator": "matmul_v1",
        "description": "explicit FP32 multiply-add over a serial K traversal",
        "required_markers": ("T.serial", "T.Cast"),
        "forbidden_markers": ("T.gemm", "gemm("),
        "scaffold": (
            "T.Parallel must bind output indices with a for loop",
            "whole-tile allocation and fill stay outside the elementwise loop",
        ),
    },
    "mmac_fragment": {
        "operator": "matmul_v1",
        "description": "fragment-tiled matrix multiply using the validated T.gemm path",
        "required_markers": ("T.gemm", "T.alloc_fragment"),
        "forbidden_markers": (),
        "scaffold": (
            "T.Parallel must bind output indices with a for loop",
            "the accumulator is allocated and cleared outside the elementwise loop",
        ),
    },
}


def family_contract(family: str) -> Mapping[str, Any]:
    try:
        return FAMILY_CONTRACTS[family]
    except KeyError as exc:
        raise ValueError(f"unknown algorithm family {family!r}") from exc


def validate_family_source(source: str, family: str) -> list[dict[str, str]]:
    """Return marker findings without importing or executing the candidate."""

    contract = family_contract(family)
    findings: list[dict[str, str]] = []
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return [{"kind": "syntax_error", "detail": f"line {exc.lineno}: {exc.msg}"}]
    for marker in contract["required_markers"]:
        if marker not in source:
            findings.append({"kind": "missing_required_marker", "detail": marker})
    for marker in contract["forbidden_markers"]:
        if marker in source:
            findings.append({"kind": "forbidden_marker", "detail": marker})
    return findings


def _candidate_score(candidate: Mapping[str, Any], shape_ids: tuple[str, ...]) -> tuple[float, float, float, str]:
    speeds = candidate.get("stable_speedups", {})
    values = [float(speeds.get(shape, 0.0)) for shape in shape_ids]
    if not values or any(value <= 0.0 for value in values):
        return (float("-inf"), float("-inf"), float("-inf"), str(candidate.get("id", "")))
    geometric_mean = math.prod(values) ** (1.0 / len(values))
    return (sum(value >= 1.0 for value in values), geometric_mean, min(values), str(candidate.get("id", "")))


def choose_winner(candidates: Iterable[Mapping[str, Any]], shape_ids: Iterable[str]) -> dict[str, Any]:
    """Choose a stable valid candidate after hard correctness gating.

    The score prefers the number of shapes that are at least as fast as the
    comparison parent, then geometric mean and finally the worst shape. Invalid
    or infrastructure-blocked candidates never enter the ranking.
    """

    shapes = tuple(shape_ids)
    qualified = [candidate for candidate in candidates
                 if candidate.get("valid") is True and candidate.get("status", "confirmed") == "confirmed"]
    if not qualified:
        return {
            "status": "no_qualified_candidate",
            "winner_id": None,
            "qualified_ids": [],
            "rejected_ids": [candidate.get("id") for candidate in candidates],
        }
    winner = max(qualified, key=lambda candidate: _candidate_score(candidate, shapes))
    return {
        "status": "selected",
        "winner_id": winner.get("id"),
        "qualified_ids": [candidate.get("id") for candidate in qualified],
        "rejected_ids": [candidate.get("id") for candidate in candidates if candidate not in qualified],
        "score": _candidate_score(winner, shapes)[:3],
    }
