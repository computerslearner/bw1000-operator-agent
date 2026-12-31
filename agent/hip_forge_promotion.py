"""A tentative challenge becomes a new P only after an independent full reload."""
from __future__ import annotations

from pathlib import Path
from statistics import median

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import evaluate, read, require, restore, snapshot
from optimization.hip_forge_gates import measure, replay
from optimization.hip_geometry_routing import affected, decide, verify_routes
from optimization.shape_registry import task_shapes


def activity(graphs, ids):
    return digest({sid: graphs[sid]["code_and_launch_sha256"] for sid in sorted(ids)})


def inspect_unchanged(parent, confirmed, unchanged, *, protected=None):
    """A single sequential full-call measurement can flag drift but cannot settle it."""
    flags = {}
    for sid in sorted(unchanged):
        old = parent["wall"][sid]
        new = confirmed["wall"][sid]
        best = max(old, (protected or {}).get(sid, 0))
        crossed = [line for line in (1.0, 1.5) if best >= line > new]
        if new < old / 1.04 or crossed:
            flags[sid] = {"parent": old, "reload": new, "crossed": crossed}
    return flags


def preserved(pair, flags):
    """Require independent direct non-regression on every suspicious unchanged branch."""
    if not flags or set(pair.get("shapes", {})) != set(flags):
        return False
    for row in pair["shapes"].values():
        speeds = row.get("speedups", [])
        if (row.get("status") not in ("gain", "flat") or len(speeds) != 3
                or not median(speeds) >= 1 / 1.01):
            return False
    return True


def checked_subset(pair, flags):
    """All early alerts must have independent direct windows, even if a reload no longer flags them."""
    rows = pair.get("shapes", {})
    return not flags or (set(flags) <= rows.keys() and
                         preserved({"shapes": {key: rows[key] for key in flags}}, flags))


def promising(rows, affected_ids):
    """Spend scarce repeat windows only where the edited branch shows a credible gain."""
    for sid in affected_ids:
        row = rows[sid]
        if row["status"] == "gain":
            return True
        if (row["status"] == "unstable" and len(row["speedups"]) == 3
                and min(row["speedups"]) > 1 + row["gate"]):
            return True
    return False


def challenge(*, engine, parent, parent_eval, anchor_eval, trial, folder: Path, context,
              protected=None, seen=(), rechecks=0, before_window=None, before_build=None):
    """Return an observation. The caller alone can install the validated immutable snapshot."""
    folder.mkdir(parents=True, exist_ok=False)
    shapes = task_shapes(parent.task_key)
    ids = affected(parent, trial, shapes)
    parent_report = read(parent_eval["report"])
    parent_graphs = verify_routes(parent, parent_report)
    observation = {"parent_id": parent_eval["candidate_id"], "affected": sorted(ids),
                   "rechecks": 0, "promote": False, "local_gains": [], "reasons": []}

    def finish(*reasons):
        observation["reasons"].extend(reasons)
        save(folder / "outcome.json", observation)
        return observation

    if not ids:
        return finish("unchanged_route")
    if before_build:
        before_build()
    trial_eval, status = evaluate(engine, trial, folder / "trial", reference=parent_report)
    if not status.passed:
        observation["diagnostic"] = status.diagnostic
        return finish(status.failed_stage)
    trial_report = read(trial_eval["report"])
    graphs = verify_routes(trial, trial_report)
    key = activity(graphs, ids)
    observation.update(candidate=trial_eval, graph_key=key, parent_graph_key=activity(parent_graphs, ids))
    if key == observation["parent_graph_key"] or key in seen:
        return finish("duplicate_device_code")
    if any(graphs[sid]["graph_sha256"] != parent_graphs[sid]["graph_sha256"]
           for sid in set(graphs) - ids):
        return finish("cross_branch_graph_drift")

    # Fix the primary target set before any pair. Alerts cannot supply a gain or a split.
    early = inspect_unchanged(parent_eval, trial_eval, set(graphs) - ids, protected=protected)
    observation["early_flags"] = early
    save(folder / "targets.json", {"changed": sorted(ids), "early_flags": early,
                                    "source": trial_eval["report_sha256"]})

    def pair(ref, name, targets):
        def run(path):
            d = measure(engine, ref, trial_eval, targets, path, before_window=before_window)
            require(replay(path) == d, "inconsistent raw windows")
            return d
        first = run(folder / name)
        classes = {v["status"] for v in first["shapes"].values()}
        if ("unstable" in classes and not classes.intersection(("loss", "unconfirmed"))
                and (context.get("arm") != "M2" or promising(first["shapes"], ids))
                and observation["rechecks"] < rechecks):
            observation["rechecks"] += 1
            observation[name + "_first"] = first
            return run(folder / (name + "-repeat"))
        return first

    parent_pair = pair(parent_eval, "vs-parent", ids | set(early))
    observation["parent_pair"] = parent_pair
    if not checked_subset(parent_pair, early):
        observation["local_gains"] = sorted(sid for sid in ids if parent_pair["shapes"][sid]["status"] == "gain")
        return finish("early_cross_branch_not_preserved")
    other = parent_eval["candidate_id"] != anchor_eval["candidate_id"]
    statuses = [parent_pair["shapes"][sid]["status"] for sid in ids]
    anchor_pair = None
    if other and "gain" in statuses and all(s in ("gain", "flat") for s in statuses):
        anchor_pair = pair(anchor_eval, "vs-anchor", ids)
        observation["anchor_pair"] = anchor_pair
    verdict = decide(affected_ids=ids, parent=parent_eval, trial=trial_eval, anchor=anchor_eval,
                     protected=protected, versus_parent=parent_pair, versus_anchor=anchor_pair)
    observation.update(local_gains=verdict["local_gains"], verdict=verdict)
    if not verdict["promote"]:
        return finish(*verdict["reasons"])
    # Freeze the proposal, restore actual bytes, repeat correctness and full timing.
    candidate = folder / "proposal.json"
    snapshot(trial, engine.store, candidate, receipt=trial_eval, context=context)
    reloaded, _ = restore(candidate, engine.store, context=context, allow_assisted=True)
    if before_build:
        before_build()
    confirmed, status = evaluate(engine, reloaded, folder / "reload", reference=trial_report)
    if not status.passed:
        return finish("reload_failed")
    observation["reload"] = confirmed
    if verify_routes(reloaded, read(confirmed["report"])) != graphs:
        return finish("reload_graph_drift")
    replayed = decide(affected_ids=ids, parent=parent_eval, trial=confirmed, anchor=anchor_eval,
                      protected=protected, versus_parent=parent_pair, versus_anchor=anchor_pair)
    observation["reload_verdict"] = replayed
    if not replayed["promote"]:
        return finish("independent_reload_rejected", *replayed["reasons"])
    # One noisy PyTorch comparison on an unchanged branch must trigger a real, charged
    # same-card comparison. No retries of confirmed losses or of this extra comparison.
    flags = inspect_unchanged(parent_eval, confirmed, set(graphs) - ids, protected=protected)
    if flags:
        observation["unchanged_flags"] = flags
    pending = {k: v for k, v in flags.items() if k not in early}
    if pending:
        if observation["rechecks"] >= rechecks:
            return finish("unresolved_cross_branch_slowdown")
        observation["rechecks"] += 1
        path = folder / "vs-unchanged"
        check = measure(engine, parent_eval, confirmed, sorted(pending), path, before_window=before_window)
        require(check == replay(path), "changed cross-branch confirmation")
        observation["unchanged_pair"] = check
        if not preserved(check, pending):
            return finish("cross_branch_not_preserved")
    snapshot_id = snapshot(reloaded, engine.store, folder / "confirmed.json",
                           receipt=confirmed, context=context)["snapshot_id"]
    observation.update(promote=True, snapshot_id=snapshot_id)
    return finish()
