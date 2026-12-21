"""Quarantine rejected programs before tuning a repaired G0. Separate from the locked primary study."""

import argparse
from pathlib import Path

from agent.v3 import context
from agent.v3_model import freeze, propose, read
from analysis.v3_results import audit_stages, costs, require
from optimization.v3_measure import compare, pair, record, register, run
from optimization.v3_policy import first_menu
from optimization.v3_space import PANEL, ROWS, family, sha
from scripts.v3_compact_rule import ARMS, select, winner


def screened(task, sid, start, rejected, status):
    """A numeric failure blocks the same operand path on this shape only."""
    choices = first_menu(task, sid, start)
    choices.pop(rejected, None)
    if rejected and family(rejected) == "halfmm" and status == "numeric_or_runtime_failed":
        choices = {k: v for k, v in choices.items() if family(k) != "halfmm"}
    return choices


def prepare(parent, root):
    if PANEL != "transfer" or root == parent or not __debug__:
        raise ValueError("use the transfer suite and an independent directory")
    hw = read(parent / "hardware.json")
    freeze(root / "hardware.json", hw)
    freeze(root / "contract.json", read(parent / "contract.json"))
    starts = read(parent / "accepted.json")
    draft = read(parent / "g0.json")
    freeze(
        root / "design.json",
        dict(
            scope="repaired shapes only",
            seed=732,
            attempts=1,
            fallback="first remaining legal plan in generator order",
            parent=sha((parent / "accepted.json").read_bytes()),
            draft=sha((parent / "g0.json").read_bytes()),
            policy=sha(Path(__file__).read_bytes()),
        ),
    )
    intents = {}
    job = {}
    for t, rows in starts.items():
        facts, menus = {}, {}
        for s, start in rows.items():
            rejected = draft[t][s]
            if rejected == start[0]:
                continue
            status = "invalid_choice"
            if rejected:
                status = record(parent, "g0", t, s)["implementations"][rejected]["status"]
                require(status != "valid", "unexpected replacement")
            repair = record(parent, "repair", t, s)["implementations"][start[0]]
            require(repair["status"] == "valid" and repair["candidate"] == start[1], "invalid repair")
            require(register(root, t, s, start[0]) == start[1], "different parent")
            menus[s] = screened(t, s, start, rejected, status)
            facts[s] = context(parent, t, s, start, [], hw["hip_properties"]["compute_units"], "explore")
            facts[s]["rejected_initial"] = dict(plan=rejected, status=status)
        if not menus:
            continue
        ask = {s: m for s, m in menus.items() if len(m) > 1}
        picks = (
            propose(root, t, "recovery-first", ask, {s: facts[s] for s in ask}, 1, compact=True)
            if ask
            else {}
        )
        intents[t] = {}
        for s, choices in menus.items():
            start = rows[s]
            fixed = next(iter(choices), None)
            item = {"g0": start, "eligible": list(choices)}
            for arm, p in (("strong", fixed), ("model", picks.get(s, fixed))):
                item[arm] = [p, register(root, t, s, p, start[1])] if p else None
                if p:
                    pair(job, t, s, start, item[arm])
            intents[t][s] = item
    freeze(root / "intents.json", intents)
    return intents, job


def execute(parent, root):
    intents, job = prepare(parent, root)
    run(root, "search", job)
    selected, final = select(root, intents, ARMS)
    run(root, "final", final)
    stats = audit_stages(root)
    stats["usage"] = costs(root)
    stats["rows"] = []
    releases = {k: {} for k in ARMS}
    for t, rows in intents.items():
        for k in ARMS:
            releases[k][t] = {}
        for s, item in rows.items():
            require(s in ROWS[t], "unregistered repair")
            start = item["g0"]
            results = {"task": t, "id": s, "initial": start[0]}
            for k in ARMS:
                trial = item[k]
                action = trial[0] if trial else None
                attempt = (
                    compare(root, "search", t, s, start[0], action) if trial else {"outcome": "no_trial"}
                )
                pick = selected[t][s][k]
                confirm = compare(root, "final", t, s, start[0], pick[0])
                release = winner(root, "final", t, s, start, pick)
                require(
                    len(compare(root, "final", t, s, "torch", release[0])["ratios"]) == 3,
                    "invalid release",
                )
                releases[k][t][s] = release
                results[k] = dict(action=action, search=attempt, final=confirm, release=release[0])
            stats["rows"].append(results)
    freeze(root / "audit.json", stats)
    for k in ARMS:
        freeze(root / ("release.json" if k == "strong" else "model_release.json"), releases[k])
    print("verified", len(stats["rows"]), "repairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    (prepare if args.prepare else execute)(args.parent.resolve(), args.root.resolve())
