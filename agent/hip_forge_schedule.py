"""Q06. Eligibility is derived from durable decisions, never from a fallback target."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
import statistics
import time

from agent.hip_forge_generation import digest
from agent.hip_forge_usage import TokenAccount
from agent.hip_forge_runtime import read, require
from optimization.hip_geometry_routing import group_shapes, variant_for, verify_routes
from optimization.hip_live_runner import _logical_io_bytes


def round_limit(groups):
    require(type(groups) is int and groups > 0, "expected nonempty initial partition")
    return min(16, 2 * groups + 4)


class StopBudget(RuntimeError):
    budget = True


@dataclass(frozen=True)
class Limits:
    rounds: int
    requests: int
    tokens: int
    seconds: float
    final_seconds: float
    challenge_seconds: float
    shape_windows: int
    builds: int

    def __post_init__(self):
        require(all(math.isfinite(v) and v > 0 for v in asdict(self).values())
                and self.rounds <= 16 and self.final_seconds < self.seconds, "invalid experiment cap")


class Ledger(TokenAccount):
    """Count attempts, including failed dispatches. Unknown usage prevents a fresh call."""
    def __init__(self, limits, *, clock=time.monotonic, start_time=None, thinking=None, shape_count=None):
        self.limits, self.clock = limits, clock
        # Legacy receipt replay predates the explicit population in the live search.
        self.shape_count = 10 if shape_count is None else shape_count
        require(type(self.shape_count) is int and self.shape_count > 0, "missing evaluation population")
        self.start = clock() if start_time is None else start_time
        self.requests = self.tokens = self.rechecks = self.shape_windows = self.builds = 0
        self.init_tokens(thinking)

    def snapshot(self):
        return {**self.token_snapshot(), "limits": asdict(self.limits), "elapsed": round(self.clock() - self.start, 3),
                "requests": self.requests, "tokens": self.tokens, "unknown_usage": self.unknown,
                "rechecks": self.rechecks, "shape_windows": self.shape_windows, "builds": self.builds}

    def ensure(self, *, requests=0, tokens=0, builds=0, windows=0, seconds=0, final=False):
        cap = self.limits
        elapsed = self.clock() - self.start
        for metric, used, limit in (
            ("time", elapsed + seconds + (0 if final else cap.final_seconds), cap.seconds),
            ("requests", self.requests + requests, cap.requests),
            ("tokens", (self.tokens if self.thinking is None else self.charged_tokens) + tokens, cap.tokens),
            ("builds", self.builds + builds + (0 if final else self.shape_count), cap.builds),
            ("shape_windows", self.shape_windows + windows, cap.shape_windows),
            ("unknown_usage", int(self.unknown and not final), 0),
        ):
            if used > limit:
                raise StopBudget(metric)

    def check_round(self, shape_count, *, dual=False, requests=2, domain_size=None):
        # The first direct pair may include already flagged paths outside the edited group.
        # Reserve the full union before dispatch. Failed attempts and guard windows still charge individually.
        total = shape_count if domain_size is None else domain_size
        require(0 < shape_count <= total, "invalid comparison domain")
        windows = 5 * (total + (shape_count if dual else 0))
        if domain_size is not None and self.rechecks < 2:
            windows += 5 * total
        runs = 4 if domain_size is not None else 2
        self.ensure(requests=requests, tokens=2048 * requests, builds=self.shape_count * runs + 2 * windows,
                    seconds=self.limits.challenge_seconds, windows=windows)

    def window(self, size, *, final=False):
        self.ensure(windows=size, builds=2 * size, final=final)
        self.shape_windows += size
        self.builds += 2 * size

    def build(self, size=None, final=False):
        size = self.shape_count if size is None else size
        self.ensure(builds=size, final=final)
        self.builds += size


def lineage(portfolio):
    roots = {k: k for k in group_shapes(portfolio)}
    for rule in portfolio.custom_splits:
        roots[rule["child_regime"]] = roots[rule["parent_regime"]]
    return roots


def m2_knobs(row):
    """Show GEMM choices once. Pipeline lives in mechanism, derived fields stay on disk."""
    knobs = row.get("knobs", {})
    if "bm" not in knobs:
        return knobs
    return {k: knobs[k] for k in ("bm", "bn", "bk", "wm", "wn", "group_m", "kk_dbuf",
                                  "pad_a", "pad_b", "b_layout", "precision", "inherited_slot") if k in knobs}


def m2_pending(history, rid):
    """Keep a partial gain as a lead. Nothing in this pool selects the deployed kernel."""
    for row in reversed(history):
        if row.get("target") != rid:
            continue
        if row.get("promote"):
            break
        gains = row.get("local_gains")
        states = Counter(row.get("statuses", {}).values())
        if row.get("partial"):
            return {"round": row["round"], "mechanism": row["mechanism"], "knobs": m2_knobs(row),
                    "passes": {k: {s: len(v) for s, v in rows.items() if v}
                               for k, rows in row["partial"].items()}}
        if gains and (states["unstable"] or states["loss"]):
            return {"round": row["round"], "mechanism": row["mechanism"], "confirmed": len(gains),
                    "unstable": states["unstable"], "loss": states["loss"], "knobs": m2_knobs(row)}
    return None


def m2_experience(history, rid):
    """Recent measured promotions on other groups of this run, with their original scope."""
    notes = {}
    for row in reversed(history):
        origin = row.get("target")
        if (not origin or origin == rid or origin in notes or not row.get("promote")
                or not row.get("graph_key")):
            continue
        wins = [v["median"] for k, v in row.get("timing", {}).items()
                if row["statuses"].get(k) == "gain" and "median" in v]
        if not wins:
            continue
        notes[origin] = {"from_group": origin, "round": row["round"], "mechanism": row["mechanism"],
                         "hypothesis": row.get("intent", "")[:160], "knobs": m2_knobs(row),
                         "gains": len(wins), "minimum_paired_gain": round(min(wins), 3)}
        if len(notes) == 3:
            break
    return list(notes.values())


def layout_class(mechanism):
    if mechanism.startswith("catalog/pipeline=kmajor_f16_"):
        return "packed_f16"
    if mechanism.startswith("catalog/pipeline="):
        return "packed" if "=kmajor_" in mechanism else "tiled"
    return None


MASKED_B_SLOT = "slot_patch/GEMM_MASKED_B_ORDER"
GFX936_CUS = 80


def _blockers(history):
    blockers = defaultdict(set)
    for row in history:
        target = row.get("target")
        if row.get("promote"):
            blockers.pop(target, None)
            for affected in blockers.values():
                affected.discard(target)
        elif target:
            for other in row.get("blocked_by", ()):
                if other != target:
                    blockers[other].add(target)
    return blockers


def control_due(history):
    """One priority visit per observed dependency. Do not alternate forever on a stale flag."""
    owed = {}
    for row in history:
        target = row.get("target")
        owed.pop(target, None)
        if row.get("promote"):
            for pending in owed.values():
                pending.discard(target)
        else:
            for control in row.get("blocked_by", ()):
                if control != target:
                    owed.setdefault(control, set()).add(target)
    return sorted((k for k in owed if owed[k]), key=lambda k: -len(owed[k]))


def parameter_misses(recent):
    n = 0
    for row in reversed(recent):
        if row.get("promote") or row.get("blocked_by"):
            break
        if row.get("action") == "instantiate_skeleton":
            n += 1
    return n


def split_recovery(recent):
    """One full-group experiment after a split failed to preserve the inherited path."""
    if not recent:
        return None
    last = recent[-1]
    if (last.get("action") != "split" or last.get("promote")
            or "inherited_anchor_not_preserved" not in last.get("reasons", ())):
        return None
    # This exit precedes decide(), so local_gains may still be empty. Count the
    # raw affected-shape statuses of this pass, never a best-of-window subset.
    gains = {sid for sid, status in last.get("statuses", {}).items() if status == "gain"}
    proof = last.get("split_evidence", {})
    parent = next((r for r in recent[:-1] if r.get("round") == proof.get("round")), None)
    if (not parent or parent.get("promote") or not proof.get("graph")
            or proof["graph"] != parent.get("graph_key")
            or any(not last.get(k) or last[k] != parent.get(k) for k in ("source_group", "group_launch"))
            or len(gains.intersection(parent.get("local_gains", ()))) < 2):
        return None
    return dict(round=parent["round"], mechanism=parent["mechanism"], knobs=m2_knobs(parent),
                split_round=last["round"], confirmed=len(gains), rejected="inherited_anchor_not_preserved")


def hw_groups(groups, history, *, stage):
    """Expose all currently legal mechanisms. Only the model decides whether knobs suffice."""
    from agent.hip_forge_bottleneck import THRESHOLDS
    require(stage in (1, 2), "unknown planning stage")
    blockers, due = _blockers(history), control_due(history)
    result = {}
    for rid, group in groups.items():
        recent = [r for r in history if r.get("target") == rid]
        missed = parameter_misses(recent) >= 2
        pending = m2_pending(history, rid)
        events = []
        if group["weakest"] < 1.5:
            events.append("below_reference" if group["weakest"] < 1 else "below_target")
        # A strong starting ratio can hide substantial service time on a fused call.
        profile = group["bottleneck_profile"]
        if profile["ranked_tags"] and any(
                s["metrics"]["analytical_roofline"].get("wall_gap_us", 0) >
                s["metrics"]["measured"]["us"]*(1-THRESHOLDS["effective_pct"]/100) for s in profile["shapes"]):
            events.append("roofline_headroom")
        recovery = split_recovery(recent) if stage == 2 else None
        catalog = [m for m in group["mechanisms"] if m.startswith("catalog/")]
        if recovery and catalog:
            pending = recovery
            events.append("retry_whole_group")
        elif group.get("split_options"):
            events.append("split_available")
        elif pending:
            events.append("partial_gain")
        if rid in due:
            events.append("blocking_other_gains")
        if stage == 2 and not events:
            continue
        # Headroom is a hypothesis, not a perpetual reason to retry a healthy group.
        # A genuine split or a fresh external dependency still reopens the discussion.
        refined = [r for r in recent if r.get("stage") == 2]
        if (stage == 2 and (refined or any(r.get("promote") for r in recent))
                and group["weakest"] >= 1.5 and rid not in due
                and not group.get("split_options") and "retry_whole_group" not in events):
            continue
        if missed:
            events.append("two_parameter_misses")
        if group.get("stall_exhausted"):
            events.append("mechanism_stalled")
        options = group["mechanisms"]
        split = [m for m in options if m.startswith("split/") and m[6:] in group.get("split_options", {})]
        if "retry_whole_group" in events:
            options = catalog
        elif stage == 2 and split:
            options = split
        elif recent and recent[-1].get("numeric_failure"):
            old = recent[-1]
            arithmetic = old["numeric_failure"].get("knobs",{})
            alternate = [m for m in options if m != old["mechanism"] or "precision" in arithmetic]
            if alternate:
                options = alternate
                events.append("change_arithmetic")
        if options:
            result[rid] = {**group, "mechanisms":options, "events": events, "pending": pending,
                           "unblocks": sorted(blockers[rid]) if rid in due else []}
            if "change_arithmetic" in events and arithmetic.get("precision"):
                result[rid]["failed_arithmetic"] = arithmetic["precision"]
            if rid in due and recent and not recent[-1].get("promote"):
                result[rid]["avoid_strategy"] = recent[-1].get("strategy")
    return result


def m2_groups(groups, history, *, stage):
    """Apply stage permissions after ordinary eligibility, including cooldown and coverage."""
    require(stage in (1, 2), "unknown planning stage")
    blockers = _blockers(history)
    result = {}
    for rid, group in groups.items():
        pending = m2_pending(history, rid)
        events = []
        slow = group["weakest"] < 1.5
        if slow:
            events.append("below_reference" if group["weakest"] < 1 else "below_target")
        if group.get("split_options"):
            events.append("split_available")
        elif pending:
            events.append("partial_gain")
        if group.get("stall_exhausted") and slow:
            events.append("mechanism_stalled")
        if blockers[rid] and slow:
            events.append("blocking_other_gains")
        if stage == 2 and not events:
            continue
        swept = any(r.get("target") == rid and r.get("action") == "instantiate_skeleton"
                    and r.get("challenge") and r.get("graph_key") for r in history)
        menu = [m for m in group["mechanisms"] if m.startswith("catalog/")
                or stage == 2 and (m.startswith("split/") or slow and swept)]
        if MASKED_B_SLOT in menu:
            if any(r.get("target") == rid and r.get("mechanism") == MASKED_B_SLOT for r in history):
                menu.remove(MASKED_B_SLOT)
            else:
                events.append("masked_b_stride")
        # A single tile can saturate the large grid while starving the smaller one.
        # Keep the incumbent layout available for a joint retile in this case.
        contrast = None
        if stage == 2 and slow and any(layout_class(m) for m in menu):
            grids = [math.prod(r["grid"]) for r in group["details"] if r.get("grid")]
            uneven = bool(grids) and min(grids) < GFX936_CUS <= max(grids)
            if uneven:
                events.append("uneven_grid")
            reused = group["implementation"].endswith("+slot:GEMM_MASKED_B_ORDER")
            if reused:
                events.append("retile_with_b_order")
            tested = {layout_class(r["mechanism"]) for r in history
                      if r.get("target") == rid and r.get("statuses")
                      and set(r["statuses"].values()) <= {"gain", "loss", "flat"}}
            unseen = {layout_class(m) for m in menu} - tested - {None}
            if unseen and tested - {None} and not (uneven or reused):
                contrast = sorted(unseen)
                menu = [m for m in menu if layout_class(m) in unseen or layout_class(m) is None]
        if menu:
            result[rid] = {**group, "mechanisms": menu, "events": events, "pending": pending,
                           "contrast": contrast, "unblocks": sorted(blockers[rid])}
    return result


STALLS = {"duplicate_device_code": "repeat_stall", "precheck_duplicate_knobs": "repeat_stall",
          "repeated_repair": "repair_stall", "repair_exhausted": "repair_stall",
          "unchanged_route": "unchanged_stall"}
STALLED_STOP = "all_groups_stalled_or_exhausted"


def stop_reason(blocked):
    cooled = {"cooldown", "algorithm_exhausted", "stall_cooldown", "target_stall_cooldown"}
    return STALLED_STOP if blocked and set(blocked.values()) <= cooled else "no_eligible_group"


def stall_reason(record):
    if record.get("promote"):
        return None
    for reason in record.get("reasons", ()):
        if reason in STALLS:
            return STALLS[reason]
    statuses = record.get("statuses", {}).values()
    return next((s for s in ("loss", "unstable", "flat") if s in statuses), None)


def trend(history, rid, weakest):
    """Count consecutive visits, not code hashes, for stalls. Only stable graphs refute performance."""
    failures = defaultdict(set)
    exhausted = set()
    consecutive = Counter()
    stalled = {}
    streak = []
    thaw = None
    for record in history:
        if record.get("target") != rid:
            if not ((len(exhausted) >= 2 or stalled or len(streak) >= 3) and thaw is None
                    and weakest < 1 and record.get("target") and record.get("promote") and record.get("graph_key")):
                continue
            thaw = record["graph_key"]
        if record.get("promote"):
            failures.clear()
            exhausted.clear()
            consecutive.clear()
            stalled.clear()
            streak.clear()
            continue
        mechanism = record.get("mechanism")
        if not mechanism:
            continue
        reason = stall_reason(record)
        if reason:
            streak.append(reason)
        else:
            streak.clear()
        if reason in STALLS.values():
            consecutive[mechanism] += 1
            if consecutive[mechanism] == 2:
                stalled[mechanism] = reason
            continue
        consecutive[mechanism] = 0
        statuses = set(record.get("statuses", {}).values())
        if not statuses or not statuses <= {"flat", "loss"} or not record.get("graph_key"):
            continue
        failures[mechanism].add(record["graph_key"])
        if len(failures[mechanism]) >= 2:
            exhausted.add(mechanism)
    return {"cooldown": len(exhausted) >= 2, "thaw": thaw, "exhausted": sorted(exhausted),
            "algorithm_exhausted": sorted(exhausted), "stall_cooldown": bool(stalled),
            "stall_exhausted": sorted(stalled), "stall_reasons": stalled,
            "last_stall_reason": streak[-1] if streak else None,
            "target_stall_cooldown": len(streak) >= 3, "failure_streak": streak[-3:]}


def eligible(groups, roots, history, remaining, *, cooldowns=None):
    """Coverage counts the initial lineage once, including both sides of a split."""
    require(all(rid in roots for rid in groups), "unbound group")
    seen = [roots[r["target"]] for r in history if r.get("target") in roots]
    visited = Counter(seen)
    available, blocked, yielding = {}, {}, {}
    for rid, g in groups.items():
        state = trend(history, rid, g["weakest"])
        if cooldowns is not None and state["stall_exhausted"]:
            cooldowns[rid] = dict(state["stall_reasons"])
        options = [m for m in g["mechanisms"] if m not in state["algorithm_exhausted"]
                   and m not in state["stall_exhausted"]]
        cause = ("round_cap" if remaining <= 0 else "budget" if not g["affordable"]
                 else "cooldown" if state["cooldown"] else "no_legal_mechanism" if not g["mechanisms"]
                 else "stall_cooldown" if not options and state["stall_cooldown"]
                 else "algorithm_exhausted" if not options else "")
        if cause:
            blocked[rid] = cause
            continue
        if state["target_stall_cooldown"]:
            yielding[rid] = state["failure_streak"]
        public = {k: state[k] for k in ("cooldown", "exhausted", "thaw", "stall_exhausted")}
        available[rid] = {**g, **public, "visits": visited[roots[rid]], "mechanisms": options}
    # A sole remaining group can try another mechanism if it never had a legal
    # alternative. Once another group actually took over, its failure cannot thaw us.
    last = next((r["target"] for r in reversed(history) if r.get("target") in groups), None)
    sole = len(available) == 1
    for rid, causes in yielding.items():
        if sole and last == rid:
            continue
        blocked[rid] = "target_stall_cooldown"
        if cooldowns is not None:
            cooldowns.setdefault(rid, {})["target_stall_cooldown"] = causes
        del available[rid]
    waiting = {roots[k] for k in available if not visited[roots[k]]}
    for rid in list(available):
        if remaining <= len(waiting) and roots[rid] not in waiting:
            blocked[rid] = "reserve_unvisited"
        elif waiting and len(seen) >= 2 and seen[-2:] == [roots[rid]] * 2:
            blocked[rid] = "consecutive_turns"
        else:
            continue
        del available[rid]
    return available, blocked


def observations(portfolio, receipt, *, include_spread=False, hardware=False):
    report = read(receipt["report"])
    graphs = verify_routes(portfolio, report)
    rows = {r["shape_id"]: r for r in report["timing"]["shapes"]}
    result = {}
    for rid, items in group_shapes(portfolio).items():
        details = []
        for r in items:
            sid = r["shape_id"]
            speed = receipt["wall"][sid]
            us = rows[sid]["candidate"]["wall_group_mean_us"]["median_us"]
            require(math.isfinite(us) and us > 0 and rows[sid]["wall_speedup"] == speed > 0,
                    "incomplete timing evidence")
            call = graphs[sid]["calls"][0]
            dims = r["values"]
            detail = {"shape": sid, "dims": dims, "vs_torch": round(speed, 5), "us": round(us, 4),
                      "grid": call["grid"], "threads": math.prod(call["block"]),
                      "dynamic_lds_bytes": call["shared"]}
            if include_spread:
                samples = rows[sid]["candidate"]["wall_group_mean_us"]["samples_us"]
                q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
                detail["wall_iqr"] = round((q3 - q1) / statistics.median(samples), 5)
            resources = graphs[sid].get("resources") or {}
            if hardware:
                detail.update(graph=graphs[sid]["graph_sha256"], static=resources, us=us, vs_torch=speed)
            else:
                logical = sum(_logical_io_bytes(portfolio.task_key, dims))
                detail["logical_GB_s"] = round(logical / us / 1000, 2)
                detail["static"] = {k: resources.get(k) for k in (
                    "vgpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size",
                    "vgpr_spill_count")}
                if "K" in portfolio.abi.axes:
                    detail["logical_TF_s"] = round(2 * math.prod(dims) / us / 1e6, 3)
            details.append(detail)
        variant = variant_for(portfolio, rid)
        facts = {"parent": receipt["candidate_id"], "source": variant.source_sha256,
                 "report": receipt["report_sha256"], "group": rid, "details": details}
        result[rid] = {"evidence": digest(facts), "details": details,
                       "weakest": min(receipt["wall"][r["shape_id"]] for r in items),
                       "implementation": variant.primitive_id}
    return result


def selection(portfolio, receipt, history, budget, actions, *, dual, challenger_requests=2,
              include_spread=False, hardware=False):
    groups = observations(portfolio, receipt, include_spread=include_spread, hardware=hardware)
    total = sum(len(g["details"]) for g in groups.values())
    for rid, info in groups.items():
        info["mechanisms"] = list(actions[rid])
        if not hardware and portfolio.task_key == "reduce_sum_v1":
            info["arithmetic"] = (
                "Signed FP16 input, FP32 output and accumulation. Cancellation can dominate long rows. "
                "fp32 discards local and cross-lane rounding residuals; compensated_fp32 carries both "
                "through merges at additional instruction cost."
            )
        info["affordable"] = True
        try:
            budget.check_round(len(info["details"]), dual=dual, requests=challenger_requests, domain_size=total)
        except StopBudget:
            info["affordable"] = False
        if info["affordable"] and any(m.startswith("split/") for m in info["mechanisms"]):
            try:
                budget.check_round(total, dual=dual, requests=challenger_requests, domain_size=total)
            except StopBudget:
                info["mechanisms"] = [m for m in info["mechanisms"] if not m.startswith("split/")]
    remaining = budget.limits.rounds - len(history)
    cooldowns = {}
    allowed, blocked = eligible(groups, lineage(portfolio), history, remaining, cooldowns=cooldowns)
    return {"groups": allowed, "blocked": blocked, "stall_cooldowns": cooldowns, "remaining": max(0, remaining),
            "budget": budget.snapshot(), "route": digest(portfolio.to_summary_dict())}
