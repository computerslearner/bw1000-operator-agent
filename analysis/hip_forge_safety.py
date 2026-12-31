"""Add a separate source-safety decision without overwriting a historical Q07 result."""
from __future__ import annotations

import hashlib
from pathlib import Path

from agent.hip_forge_runtime import read, require, restore, sha
from optimization.candidates import CandidateStore
from optimization.hip_geometry_routing import group_shapes, variant_for
from optimization.shape_registry import task_shapes


def inspect_routes(portfolio, *, check=None):
    if check is None:
        from optimization.hip_v7_preflight import row_alignment_hazards as check
    issues = []
    for group, members in group_shapes(portfolio).items():
        variant = variant_for(portfolio, group)
        for row in members:
            errors = check(portfolio.abi, variant.hip_source, [row])
            if errors:
                issues.append({"group": group, "shape": row["shape_id"], "source": variant.source_sha256,
                               "errors": errors})
    return issues


def inspect_member(block, name, expected, *, check=None):
    """Use a pinned Q07 receipt, then inspect each attempted edit and the actual final dispatch."""
    if check is None:
        from optimization.hip_v7_preflight import row_alignment_hazards as check
    origin = name.endswith("-origin")
    require("/" not in name and "\\" not in name and (origin or name.endswith(("-M", "-K", "-F"))),
            "unregistered member")
    folder = block / "q07-audit" if origin else block / "q07-audit/arms"
    path = folder / (name + ".json")
    require(sha(path) == expected, "changed audit receipt")
    entry = read(path)["entry"]
    run = block / "q07" / name
    require(name == f'{entry["task"]}-d{entry["index"]}-{entry["arm"]}'
            and sha(run / "result.json") == entry["source"], "wrong reviewed member")
    doc = read(run / "result.json")
    summary = doc["initial"]
    ctx = doc["context"]
    marker_root = run
    if origin:
        marker = run / (entry["origin"] + ".json")
    elif entry["eligible"]:
        marker = Path(summary["selected"])
    else:
        require(entry["origin"] == "B" and not summary.get("rounds"), "unrecognized starting point")
        marker_root = run.parent / (name[:-1] + "origin")
        ctx = read(marker_root / "context.json")
        marker = marker_root / "B.json"
    require(marker.resolve().is_relative_to(marker_root.resolve()), "foreign checkpoint")
    portfolio, receipt = restore(marker, CandidateStore(), context=ctx, allow_assisted=entry["origin"] == "B")
    require(receipt["candidate_id"] == entry["candidate"], "not the reviewed selection")
    delivered = inspect_routes(portfolio, check=check)
    trials = []
    materialized = 0
    domain = {r["shape_id"]: r for r in task_shapes(entry["task"])}
    for step in summary.get("rounds", []):
        turn = run / f'round-{step["round"]:02d}'
        require(step == read(turn / "settled.json"), "altered decision")
        for i, log in enumerate(step.get("attempts", [])):
            if "source" not in log:
                continue
            place = turn / f"code-{i}"
            source = read(place / "variant.json")["hip_source"]
            require(hashlib.sha256(source.encode()).hexdigest() == log["source"], "altered source")
            materialized += 1
            inputs = read(turn / "offer.json")["groups"][step["target"]]["details"]
            rows = [domain[item["shape"]] for item in inputs]
            require(rows and all(r["values"] == d["dims"] for r, d in zip(rows, inputs)), "changed geometry")
            errors = check(portfolio.abi, source, rows)
            if errors:
                evaluated = (place / "challenge/trial/eval_receipt.json").is_file()
                trials.append({"round": step["round"], "attempt": i, "group": step["target"],
                               "source": log["source"], "errors": errors, "evaluated": evaluated,
                               "installed": step["promote"] and i == len(step["attempts"]) - 1})
    return {"receipt": expected, "candidate": entry["candidate"], "materialized": materialized,
            "trials": trials, "selected": delivered, "clear": not delivered and
            not any(t["evaluated"] or t["installed"] for t in trials)}


def gate(panel, members):
    """Expose raw timings, but a known unsafe execution cannot qualify a system or win a contrast."""
    from analysis.hip_forge_postflight import pair_summary
    require(members.keys() == panel["receipts"].keys() and
            all(row["receipt"] == panel["receipts"][k] for k, row in members.items()), "incomplete safety panel")
    flagged = sorted(name for name, row in members.items() if not row["clear"] or row["selected"] or
                     any(t["evaluated"] or t["installed"] for t in row["trials"]))
    pairs = []
    for row in panel["paired"]:
        prefix = f'{row["task"]}-d{row["index"]}-'
        require(all(prefix + arm in members for arm in ("origin", "M", row["other"])),
                "pair missing a source review")
        rejected = [prefix + arm for arm in ("origin", "M", row["other"]) if prefix + arm in flagged]
        pairs.append({**row, "status": "source_review_failed", "excluded": rejected} if rejected else dict(row))
    conditions = dict(panel.get("conditions") or {}, source_review=not flagged)
    return {"flagged": flagged, "selected": sorted(k for k, r in members.items() if r["selected"]),
            "pairs": pairs, "measured_pairs": pair_summary(pairs), "conditions": conditions,
            "eligible": bool(panel["meets_development_gates"]) and not flagged,
            "scope": "direct FP16 vector row casts only, not a general memory-safety proof"}


def apply_review(panel, block, *, check=None):
    """Keep timed directions available for diagnosis. Only cleared pairs enter the reviewed directions."""
    members = {name: inspect_member(block, name, h, check=check) for name, h in panel["receipts"].items()}
    result = gate(panel, members)
    return {**panel, "safety": {"members": members, "scope": result["scope"], "flagged": result["flagged"],
                                "selected": result["selected"]},
            "timing_only_pairs": panel["paired"], "timing_only_summary": panel["measured_pairs"],
            "paired": result["pairs"], "measured_pairs": result["measured_pairs"],
            "conditions": result["conditions"] if panel["conditions"] is not None else None,
            "meets_development_gates": result["eligible"]}
