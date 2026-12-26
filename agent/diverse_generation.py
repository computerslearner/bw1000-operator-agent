"""Group-level bookkeeping for two deliberately different G0 families.

This module does not call the model or the device runner. It gives those
existing components a small, serialisable protocol so a failed family cannot
silently become a parent and infrastructure failures do not consume source
repair budget.
"""

from __future__ import annotations

from typing import Any, Iterable

from agent.generation_family_contract import FAMILY_CONTRACTS, choose_winner, family_contract


VERSION = "diverse-g0-v1"
DEFAULT_FAMILIES = ("scalar_fma", "mmac_fragment")


def new_group(task: str, shape_ids: Iterable[str], *, families: Iterable[str] = DEFAULT_FAMILIES,
              repair_budget: int = 2, structural_probe_budget: int = 1) -> dict[str, Any]:
    family_ids = tuple(families)
    if not task or len(family_ids) != 2 or len(set(family_ids)) != 2:
        raise ValueError("a diverse G0 group requires exactly two distinct families")
    for family in family_ids:
        family_contract(family)
    if repair_budget < 0 or structural_probe_budget < 0:
        raise ValueError("budgets must be non-negative")
    return {
        "schema_version": VERSION,
        "task": task,
        "shape_ids": list(shape_ids),
        "families": list(family_ids),
        "budgets": {
            "compile_repairs_per_family": repair_budget,
            "structural_probe_per_family": structural_probe_budget,
        },
        "candidates": [],
        "selection": None,
    }


def add_candidate(group: dict[str, Any], *, family: str, candidate_id: str, phase: str,
                  status: str, valid: bool | None = None,
                  stable_speedups: dict[str, float] | None = None,
                  error: str | None = None, failure_class: str | None = None,
                  parent_id: str | None = None, evidence: Any = None) -> dict[str, Any]:
    if group.get("schema_version") != VERSION:
        raise ValueError("unknown diverse G0 group schema")
    if family not in group["families"]:
        raise ValueError(f"family {family!r} is not part of this group")
    if phase not in {"g0", "structural_probe"}:
        raise ValueError("candidate phase must be g0 or structural_probe")
    if any(row["candidate_id"] == candidate_id for row in group["candidates"]):
        raise ValueError("candidate id is already registered in this group")
    if status == "confirmed" and valid is not True:
        raise ValueError("confirmed candidates must be marked valid")
    if failure_class == "infrastructure_blocked" and valid is True:
        raise ValueError("infrastructure-blocked candidates cannot be valid")
    row = {
        "family": family,
        "candidate_id": candidate_id,
        "phase": phase,
        "status": status,
        "valid": valid,
        "stable_speedups": dict(stable_speedups or {}),
        "parent_id": parent_id,
        "evidence": evidence,
    }
    if error:
        row["error"] = error[:1800]
    if failure_class:
        row["failure_class"] = failure_class
    group["candidates"].append(row)
    return row


def _family_has_confirmed(group: dict[str, Any], family: str) -> bool:
    return any(row["family"] == family and row["status"] == "confirmed" and row["valid"] is True
               for row in group["candidates"])


def select_group_winner(group: dict[str, Any]) -> dict[str, Any]:
    if group.get("schema_version") != VERSION:
        raise ValueError("unknown diverse G0 group schema")
    if any(not _family_has_confirmed(group, family) for family in group["families"]):
        result = {"status": "selection_unresolved", "winner_id": None,
                  "reason": "each family needs at least one confirmed candidate"}
        group["selection"] = result
        return result
    result = choose_winner(
        [{"id": row["candidate_id"], "family": row["family"], "valid": row["valid"],
          "status": row["status"], "stable_speedups": row["stable_speedups"]}
         for row in group["candidates"]], tuple(group["shape_ids"]))
    group["selection"] = result
    if result["winner_id"] is not None:
        group["incumbent_id"] = result["winner_id"]
        winner = next(row for row in group["candidates"] if row["candidate_id"] == result["winner_id"])
        group["incumbent_family"] = winner["family"]
    return result


def handoff(group: dict[str, Any]) -> dict[str, Any]:
    """Return the compact context allowed into the next optimization stage."""

    if group.get("selection", {}).get("winner_id") is None:
        raise ValueError("cannot hand off a group without a selected winner")
    winner_id = group["selection"]["winner_id"]
    winner = next(row for row in group["candidates"] if row["candidate_id"] == winner_id)
    return {
        "version": VERSION,
        "task": group["task"],
        "root_families": list(group["families"]),
        "incumbent_id": winner_id,
        "incumbent_family": winner["family"],
        "parent_evidence": winner.get("evidence"),
        "locked_algorithm_family": winner["family"],
        "rule": "later patches inherit incumbent_id; failed candidates cannot become parents",
    }
