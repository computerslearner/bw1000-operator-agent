"""HIP-Forge geometry-only splits and conservative whole-portfolio promotion."""
from __future__ import annotations

import math
import statistics
from dataclasses import replace

from optimization.hip_multishape import (
    classify_operator_shape, partition_task_shapes, validate_custom_split,
)
from optimization.shape_registry import task_shapes


def _require(test, why):
    if not test:
        raise ValueError(why)


def group_shapes(portfolio, rows=None):
    return partition_task_shapes(portfolio.task_key, task_shapes(portfolio.task_key) if rows is None else rows,
                                 custom_splits=portfolio.custom_splits, regime_mode=portfolio.regime_mode)


def variant_for(portfolio, rid):
    return portfolio.variants.get(rid, portfolio.variants["__default__"])


def route_table(portfolio, rows=None):
    result = {}
    for rid, members in group_shapes(portfolio, rows).items():
        v = variant_for(portfolio, rid)
        for r in members:
            dims = tuple(r["values"])
            _require(dims not in result, "duplicate development geometry")
            launch = v.launch_spec.resolve_for_dims(portfolio.abi.axes, dims, len(portfolio.abi.args))
            result[dims] = {"regime_id": rid, "source_hash": v.source_sha256, "launch": launch}
    return result


def split_portfolio(parent, rule, *, conflict, rows=None):
    """Only separable, multi-geometry positive evidence can nominate a new child."""
    _require(len(parent.custom_splits) < 2, "split cap")
    _require(set(rule) == {"parent_regime", "child_regime", "expr", "op", "threshold"},
             "extra routing metadata")
    split = validate_custom_split(rule)
    rid, child = split["parent_regime"], split["child_regime"]
    _require(split["expr"] in parent.abi.axes + ("NUMEL",), "only one geometry axis or volume")
    _require(split["op"] in ("<=", ">="), "unsupported boundary")
    _require(split["threshold"] <= 2**31 and not (split["threshold"] & (split["threshold"]-1)),
             "boundary must be a power of two")
    _require(all(s["expr"] != split["expr"] or
                 rid not in (s["parent_regime"], s["child_regime"]) for s in parent.custom_splits),
             "nested interval on the same axis")
    groups = group_shapes(parent, rows)
    _require(rid in groups and child not in groups and child not in parent.variants
             and not child.startswith("__"), "unknown parent or colliding child")
    _require(set(conflict) == {row["shape_id"] for row in groups[rid]}, "stale conflict")
    _require(set(conflict.values()) <= {"gain", "loss", "flat", "unstable", "unconfirmed"}
             and "gain" in conflict.values() and any(s in ("loss", "unstable", "unconfirmed")
                                                     for s in conflict.values()), "no evidence conflict")
    prior = variant_for(parent, rid)
    # Both sides inherit the confirmed implementation. A pending challenge is never inherited.
    result = parent.with_variant(replace(prior, regime_id=child), extra_splits=[split])
    next_groups = group_shapes(result, rows)
    sides = [next_groups.get(key, []) for key in (rid, child)]
    _require(all(len({tuple(r["values"]) for r in side}) >= 2 for side in sides),
             "split requires two distinct geometries on both sides")
    _require(all(conflict[r["shape_id"]] in ("gain", "flat") for r in sides[1])
             and sum(conflict[r["shape_id"]] == "gain" for r in sides[1]) >= 2,
             "insufficient support for the winning branch")
    before, after = route_table(parent, rows), route_table(result, rows)
    _require(set(before) == set(after) and all(
        b["source_hash"] == after[k]["source_hash"] and b["launch"] == after[k]["launch"]
        for k, b in before.items()), "split failed to inherit execution")
    return result


def split_options(parent, rid, conflict):
    """Enumerate legal separating thresholds independently of shape names or order."""
    choices = []
    rows = group_shapes(parent).get(rid, [])
    if len(rows) < 4 or len(parent.custom_splits) >= 2:
        return choices
    seen = set()
    for axis in parent.abi.axes + ("NUMEL",):
        vals = [math.prod(r["values"]) if axis == "NUMEL" else r["values"][parent.abi.axes.index(axis)]
                for r in rows]
        for i in range(1, max(vals).bit_length()):
            for op in ("<=", ">="):
                threshold = 1 << i
                membership = tuple(sorted(tuple(r["values"]) for r, value in zip(rows, vals)
                                          if (value <= threshold if op == "<=" else value >= threshold)))
                if len(membership) < 2 or len(rows)-len(membership) < 2 or membership in seen:
                    continue
                split = {"parent_regime": rid, "child_regime": f"{rid}_branch{len(parent.custom_splits)+1}",
                         "expr": axis, "op": op, "threshold": threshold}
                try:
                    split_portfolio(parent, split, conflict=conflict)
                except ValueError:
                    continue
                seen.add(membership)
                choices.append(split)
    return choices


def affected(parent, candidate, rows):
    """Find every changed route or launch, including an unexpected cross-branch change."""
    _require(parent.task_hash == candidate.task_hash and parent.abi == candidate.abi
             and parent.regime_mode == candidate.regime_mode, "incompatible portfolios")
    before, after = route_table(parent, rows), route_table(candidate, rows)
    permuted = [{**row, "shape_id": str(i)} for i, row in enumerate(reversed(rows))]
    _require(route_table(candidate, permuted) == after, "name or order dependent route")
    changed = {r["shape_id"] for r in rows if before[tuple(r["values"])] != after[tuple(r["values"])]}
    if candidate.custom_splits != parent.custom_splits:
        # Public routing metadata changed. Confirm the unchanged side too.
        return {r["shape_id"] for r in rows}
    return changed


def graph_map(report):
    ids = {tuple(r["values"]): r["shape_id"] for r in report["coverage"]}
    result = {}
    for row in report["compile"]["shapes"]:
        sid = ids[tuple(row.get("shape", [row.get("N")]))]
        graph = row["device_graph"]
        _require(row["launch_backend"] == "prepared" and len(graph["calls"]) == 1
                 and not graph["workspace"] and bool(graph["elf_sha256"]), "invalid native graph")
        _require(sid not in result, "duplicate graph")
        result[sid] = graph
    _require(len(result) == len(ids) == len(report["coverage"]), "missing graph")
    return result


def verify_routes(portfolio, report):
    graph = graph_map(report)
    for row in report["coverage"]:
        dims = row["values"]
        rid = classify_operator_shape(portfolio.task_key, dims, custom_splits=portfolio.custom_splits,
                                      regime_mode=portfolio.regime_mode)["regime_id"]
        variant = variant_for(portfolio, rid)
        launch = variant.launch_spec.resolve_for_dims(portfolio.abi.axes, dims, len(portfolio.abi.args))
        actual = graph[row["shape_id"]]["calls"][0]
        _require(all(launch[k] == actual[k] for k in ("block", "grid", "symbol", "shared", "args")),
                 "actual dispatch differs from route")
    return graph


def decide(*, affected_ids, parent, anchor, trial, versus_parent, versus_anchor, protected=None):
    """Return the complete decision, without mutating the incumbent or the evidence pool."""
    ids = set(affected_ids)
    universe = set(parent["wall"])
    _require(ids and ids <= universe and universe == set(anchor["wall"]) == set(trial["wall"]),
             "incomplete wall coverage")
    _require(all(math.isfinite(v) and v > 0 for obs in (parent, anchor, trial)
                 for v in obs["wall"].values()), "invalid wall speedup")
    _require(all(parent[k] == anchor[k] == trial[k] for k in ("pci", "input_hash", "environment_id")),
             "cross-device or input mismatch")
    _require(trial["candidate_id"] != parent["candidate_id"], "unchanged candidate")
    rows = versus_parent["shapes"]
    anchor_rows = (rows if parent["candidate_id"] == anchor["candidate_id"]
                   else (versus_anchor or {}).get("shapes", {}))
    reasons, pool, medians = [], [], []
    for sid in sorted(ids):
        current = rows.get(sid, {})
        base = anchor_rows.get(sid, {})
        if current.get("status") == "gain":
            pool.append(sid)
        for side, item in (("current", current), ("anchor", base)):
            speed = item.get("speedups", [])
            if (item.get("status") not in ("gain", "flat") or len(speed) != 3
                    or any(not math.isfinite(v) or v <= 0 for v in speed)):
                reasons.append(f"{sid}:{side}:{item.get('status', 'unconfirmed')}")
                continue
            median = statistics.median(speed)
            if side == "current":
                medians.append(median)
            if item["status"] == "flat" and median < 1 / 1.01:
                reasons.append(f"{sid}:{side}:flat_below_anchor")
        if current.get("status") == "gain" and base.get("status") != "gain":
            reasons.append(f"{sid}:missing_direct_gain")
        for line in (1.0, 1.5):
            best = max(anchor["wall"][sid], parent["wall"][sid], (protected or {}).get(sid, 0))
            if best >= line > trial["wall"][sid]:
                reasons.append(f"{sid}:crossed_{line}")
    mean = statistics.geometric_mean(medians) if len(medians) == len(ids) else None
    if not pool:
        reasons.append("no_confirmed_gain")
    if mean is None or mean <= 1:
        reasons.append("incomplete_or_nonpositive_group_gain")
    return {"promote": not reasons, "reasons": reasons, "local_gains": pool,
            "geomean": mean, "affected": sorted(ids), "from": parent["candidate_id"],
            "to": trial["candidate_id"] if not reasons else parent["candidate_id"]}
