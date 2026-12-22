"""Compact first-choice policy versus a geometry-only rule on a fresh development panel."""

import argparse
from pathlib import Path

from agent.v3 import context
from agent.v3_model import freeze, generate, propose, read
from optimization.v3_measure import compare, initial, pair, register, run
from optimization.v3_policy import first_menu, strong_first
from optimization.v3_space import PANEL, ROWS, options, sha
from runner.contract import ROOT

ARMS = ("strong", "model")


def protocol(root):
    if PANEL != "transfer" or not __debug__:
        raise ValueError("use HLK_V3_PANEL=transfer with assertions enabled")
    files = [
        "agent/v3_model.py",
        "runner/task_registry.py",
        "optimization/v3_policy.py",
        "optimization/v3_space.py",
        "optimization/v3_measure.py",
        "runner/v3_worker.py",
        "scripts/v3_compact_rule.py",
    ]
    freeze(
        root / "design.json",
        dict(
            baseline="48a7bb5",
            panel=PANEL,
            attempts=1,
            arms=ARMS,
            initial_seed=731,
            proposal_seed=732,
            windows=3,
            delivery="strong",
            sources={f: sha((ROOT / f).read_bytes()) for f in files},
        ),
    )


def schedule(root, starts, *, rule_only=False):
    """Resolve singletons locally. Only ambiguous rows consume a model request."""
    cu = read(root / "hardware.json")["hip_properties"]["compute_units"]
    intents = {}
    job = {}
    for t, rows in starts.items():
        menus = {s: first_menu(t, s, a) for s, a in rows.items()}
        ask = {s: m for s, m in menus.items() if len(m) > 1}
        picks = {}
        if ask and not rule_only:
            facts = {s: context(root, t, s, rows[s], [], cu, "explore") for s in ask}
            picks = propose(root, t, "compact-first", ask, facts, 1, compact=True)
        intents[t] = {}
        for s, start in rows.items():
            choices = {"strong": strong_first(t, s, start)}
            if not rule_only:
                choices["model"] = picks[s] if s in ask else next(iter(menus[s]))
            arms = {"g0": start, "singleton": len(menus[s]) == 1}
            for arm, p in choices.items():
                if p is not None and p not in menus[s]:
                    raise ValueError("invalid proposal")
                arms[arm] = [p, register(root, t, s, p, start[1])] if p else None
                if p:
                    pair(job, t, s, start, arms[arm])
            intents[t][s] = arms
    freeze(root / "intents.json", intents)
    return intents, job


def winner(root, stage, t, s, start, trial):
    if not trial or trial == start:
        return start
    decision = compare(root, stage, t, s, start[0], trial[0])
    return trial if decision["outcome"] == "confirmed" else start


def select(root, intents, arms):
    job = {}
    selected = {}
    for t, rows in intents.items():
        selected[t] = {}
        for s, item in rows.items():
            start = item["g0"]
            picks = {k: winner(root, "search", t, s, start, item[k]) for k in arms}
            selected[t][s] = picks
            # Also collect reference timings for G0 if a selection has to roll back.
            pair(job, t, s, None, start)
            for p in picks.values():
                pair(job, t, s, start, p)
                pair(job, t, s, None, p)
            if "model" in picks and "strong" in picks:
                pair(job, t, s, picks["strong"], picks["model"])
    freeze(root / "selection.json", selected)
    return selected, job


def ablation(root):
    task = "matmul_bias_silu_v1"
    job = {}
    for s in ROWS[task]:
        plans = ("mmac_64_64_32", "halfmm_64_64_32")
        if set(plans).issubset(options(task, s)):
            a, b = ([p, register(root, task, s, p)] for p in plans)
            pair(job, task, s, a, b)
    return job


def execute(root, mode):
    root = root.resolve()
    protocol(root)
    rules = mode == "rule"
    arms = ("strong",) if rules else ARMS
    freeze(root / "mode.json", dict(mode=mode))
    generate(root, compact=True)
    starts = initial(root)
    if {t: set(s) for t, s in starts.items()} != {t: set(s) for t, s in ROWS.items()}:
        raise RuntimeError("incomplete G0 after repair")
    intents, job = schedule(root, starts, rule_only=rules)
    run(root, "search", job)
    selected, job = select(root, intents, arms)
    run(root, "final", job)
    if not rules:
        run(root, "ablation", ablation(root))
    from analysis.v3_compact import finish

    finish(root, starts, intents, selected, arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=("study", "rule"), default="study")
    args = parser.parse_args()
    execute(args.root, args.mode)


if __name__ == "__main__":
    main()
