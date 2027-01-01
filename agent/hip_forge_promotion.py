"""A tentative challenge becomes a new P only after an independent full reload."""
from __future__ import annotations

from pathlib import Path
from statistics import median

from agent.hip_forge_generation import digest, save
from agent.hip_forge_runtime import evaluate, read, require, restore, snapshot
from optimization.hip_forge_gates import NOISE, measure, replay
from optimization.hip_geometry_routing import affected, decide, graph_map, verify_routes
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


def c0_control_proof(folder, name, pair, sid, *, first=None):
    """Check an identical noisy control for non-regression only. No dropped window or gain."""
    passes = [(name, pair)] if first is None else [(name, first), (name + "-repeat", pair)]
    proof = []
    for path, raw in passes:
        row = raw["shapes"][sid]
        speeds = row.get("speedups", ())
        if (row["status"] not in ("gain", "flat", "unstable") or len(speeds) != 3
                or min(speeds) < 1 / 1.01 or median(speeds) < 1):
            return []
        windows = read(folder / path / "five_windows.json")
        # measure() and replay() already checked both A/A windows and the three direct pairs.
        noise = max(row["aa_drift"], *(w["summary"]["shapes"][sid]["reference"]["relative_iqr"]
                                       for w in windows))
        if row["status"] == "unstable" and noise <= NOISE:
            return []
        totals = [0., 0.]
        count = 0
        for window in windows[2:]:
            report = read(window["report"]["path"])
            timing = next(x for x in report["timing"]["shapes"] if x["shape_id"] == sid)
            for i, side in enumerate(("reference", "candidate")):
                samples = timing[side]["wall_group_mean_us"]["samples_us"]
                totals[i] += sum(samples)
                if i == 0:
                    count += len(samples)
        ratio = totals[0] / totals[1]
        if ratio < 1 / 1.01:
            return []
        proof.append({"reference_noise": noise, "min_direct": min(speeds), "median_direct": median(speeds),
                      "aggregate_ratio": ratio, "samples_per_side": count})
    return proof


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


def inherited_preserved(pair, inherited, observers):
    """Unalerted, bit-identical C0 controls report noise but cannot earn a gain or hide a loss."""
    return (checked_subset(pair, inherited - observers)
            and all(pair["shapes"][s]["status"] == "unstable" or checked_subset(pair, {s})
                    for s in observers))


def separate_c0(folder, name, pair, ids, c0_ids, *, first=None):
    """Optional M2 comparison on a mixed group. Never change the raw five-window decision."""
    rows = pair["shapes"]
    statuses = {rows[s]["status"] for s in ids}
    if not {"gain", "unstable"} <= statuses <= {"gain", "flat", "unstable"}:
        return {}
    passes = [(name, pair)] if first is None else [(name, first), (name + "-repeat", pair)]
    proof = {}
    for sid in sorted(ids & c0_ids):
        row = rows[sid]
        if row["status"] != "unstable" or max(row["max_iqr"], row["aa_drift"]) <= NOISE:
            continue
        baseline, challenger, spread = [], [], []
        for path, _ in passes:
            # measure() and replay() have already bound each full window to its two reports.
            windows = read(folder / path / "five_windows.json")
            for i, window in enumerate(windows):
                report = read(window["report"]["path"])
                timing = next(x for x in report["timing"]["shapes"] if x["shape_id"] == sid)
                baseline.extend(timing["reference"]["wall_group_mean_us"]["samples_us"])
                peer = timing["candidate"]["wall_group_mean_us"]["samples_us"]
                if i < 2:
                    baseline.extend(peer)
                else:
                    challenger.extend(peer)
                    spread.append(window["summary"]["shapes"][sid]["candidate"]["relative_iqr"])
        bound = max(.03, 3 * max(p["shapes"][sid]["aa_drift"] for _, p in passes))
        lower = min(baseline) / max(challenger)
        if max(spread) <= NOISE and lower > 1 + bound:
            proof[sid] = {"samples": [len(baseline), len(challenger)], "lower_ratio": lower,
                          "max_challenger_iqr": max(spread), "gate": bound}
    return proof


def challenge(*, engine, parent, parent_eval, anchor_eval, trial, folder: Path, context,
              protected=None, seen=(), watch=(), rechecks=0, before_window=None, before_build=None):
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

    # A split must time the entire domain. Freeze which executions actually changed
    # before the first pair. Identical paths cannot supply gains or new thresholds.
    domain = ids
    inherited = set()
    if context.get("arm") == "M2" and parent.custom_splits != trial.custom_splits:
        inherited = {s for s in domain if graphs[s]["graph_sha256"] == parent_graphs[s]["graph_sha256"]}
        ids = domain - inherited
        if not ids:
            return finish("unchanged_route")
        observation.update(affected=sorted(ids), inherited=sorted(inherited))

    # Fix the primary target set before any pair. Alerts cannot supply a gain or a split.
    early = inspect_unchanged(parent_eval, trial_eval, set(graphs) - ids, protected=protected)
    watch = (set(watch) & graphs.keys()) - domain - early.keys()
    observers = set()
    if inherited:
        # These paths keep the C0 graph, launch and implementation. Monitor all
        # windows, and require strict direct proof on any trial or reload alarm.
        initial = graph_map(read(anchor_eval["report"]))
        observers = {s for s in inherited - early.keys()
                     if graphs[s]["graph_sha256"] == initial[s]["graph_sha256"]}
    observation["early_flags"] = early
    save(folder / "targets.json", {"changed": sorted(ids), "early_flags": early,
                                    "source": trial_eval["report_sha256"],
                                    **({"reload_watch": sorted(watch)} if watch else {}),
                                    **({"inherited": sorted(inherited), "observers": sorted(observers)}
                                       if inherited else {})})

    def pair(ref, name, targets):
        def run(path):
            d = measure(engine, ref, trial_eval, targets, path, before_window=before_window)
            require(replay(path) == d, "inconsistent raw windows")
            return d
        first = run(folder / name)
        classes = {v["status"] for v in first["shapes"].values()}
        needs_check = any(v["status"] == "unstable" and s not in observers
                          for s, v in first["shapes"].items())
        if (needs_check and not classes.intersection(("loss", "unconfirmed"))
                and (context.get("arm") != "M2" or promising(first["shapes"], ids))
                and observation["rechecks"] < rechecks):
            observation["rechecks"] += 1
            observation[name + "_first"] = first
            return run(folder / (name + "-repeat"))
        return first

    def controls_ok(raw, name, alerts):
        for sid, alert in alerts.items():
            if checked_subset(raw, {sid}):
                continue
            if (context.get("arm") != "M2" or not context.get("c0_controls") or inherited
                    or alert["crossed"] or sid in domain
                    or raw["shapes"][sid]["status"] != "unstable"):
                return False
            initial = graph_map(read(anchor_eval["report"]))
            if initial[sid]["graph_sha256"] != graphs[sid]["graph_sha256"]:
                return False
            proof = c0_control_proof(folder, name, raw, sid, first=observation.get(name + "_first"))
            if not proof:
                return False
            observation.setdefault("c0_controls", {}).setdefault(name, {})[sid] = proof
        return True

    parent_pair = pair(parent_eval, "vs-parent", domain | set(early) | watch)
    observation["parent_pair"] = parent_pair
    ok = (inherited_preserved(parent_pair, set(early) | inherited, observers) if inherited
          else controls_ok(parent_pair, "vs-parent", early))
    if not ok:
        observation["local_gains"] = sorted(sid for sid in ids if parent_pair["shapes"][sid]["status"] == "gain")
        return finish("early_cross_branch_not_preserved")
    def scoring_view(raw, name):
        if context.get("arm") != "M2" or not context.get("c0_separation"):
            return raw
        at_origin = ids
        if name == "vs-parent":
            c0 = graph_map(read(anchor_eval["report"]))
            at_origin = {s for s in ids if c0[s]["graph_sha256"] == parent_graphs[s]["graph_sha256"]}
        proof = separate_c0(folder, name, raw, ids, at_origin, first=observation.get(name + "_first"))
        if not proof:
            return raw
        observation.setdefault("c0_separation", {})[name] = proof
        # This view is used only by the changed-branch decision and its reload.
        # The original statuses remain in parent_pair, anchor_pair and search history.
        scores = dict(raw["shapes"])
        for sid in proof:
            scores[sid] = {**scores[sid], "status": "gain", "basis": "c0_separation"}
        return {**raw, "shapes": scores}

    parent_pair = scoring_view(parent_pair, "vs-parent")
    other = parent_eval["candidate_id"] != anchor_eval["candidate_id"]
    statuses = [parent_pair["shapes"][sid]["status"] for sid in ids]
    anchor_pair = None
    if other and "gain" in statuses and all(s in ("gain", "flat") for s in statuses):
        anchor_pair = pair(anchor_eval, "vs-anchor", domain)
        observation["anchor_pair"] = anchor_pair
        if not inherited_preserved(anchor_pair, inherited, observers):
            return finish("inherited_anchor_not_preserved")
        anchor_pair = scoring_view(anchor_pair, "vs-anchor")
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
    for sid in observation.get("c0_controls", {}).get("vs-parent", {}):
        if sid in flags and flags[sid]["crossed"]:
            return finish("cross_branch_not_preserved")
    alarms = flags.keys() & observers
    if alarms and (not checked_subset(parent_pair, alarms) or
                   (anchor_pair and not checked_subset(anchor_pair, alarms))):
        return finish("cross_branch_not_preserved")
    pending = {k: v for k, v in flags.items() if k not in early and k not in inherited}
    # Only a real reload alert uses these predeclared controls. The measurements are
    # fresh, charged and tied to the exact graph validated again by the reload.
    covered = watch & pending.keys()
    if covered:
        observation["reload_watch"] = sorted(covered)
        if not controls_ok(parent_pair, "vs-parent", {s: pending[s] for s in covered}):
            return finish("cross_branch_not_preserved")
        pending = {k: v for k, v in pending.items() if k not in covered}
    if pending:
        if observation["rechecks"] >= rechecks:
            return finish("unresolved_cross_branch_slowdown")
        observation["rechecks"] += 1
        path = folder / "vs-unchanged"
        check = measure(engine, parent_eval, confirmed, sorted(pending), path, before_window=before_window)
        require(check == replay(path), "changed cross-branch confirmation")
        observation["unchanged_pair"] = check
        if set(check["shapes"]) != set(pending) or not controls_ok(check, "vs-unchanged", pending):
            return finish("cross_branch_not_preserved")
    snapshot_id = snapshot(reloaded, engine.store, folder / "confirmed.json",
                           receipt=confirmed, context=context)["snapshot_id"]
    observation.update(promote=True, snapshot_id=snapshot_id)
    return finish()
