"""End-to-end compact generation with deterministic, failure-aware single-shot optimization."""

import argparse
from pathlib import Path

from agent.v3_model import COMPACT_CONFIG, SEED, freeze, propose, sha
from agent.v3_recovery import screened
from optimization.v3_measure import initial, pair, record, register, run
from optimization.v3_policy import strong_first
from optimization.v3_space import PANEL, ROWS, identity, menu
from runner.contract import ROOT
from scripts.v3_compact_rule import select

GENERATION_SEED = 741
FILES = (
    "agent/v3_runtime.py",
    "agent/v3_recovery.py",
    "agent/v3_model.py",
    "optimization/v3_policy.py",
    "optimization/v3_space.py",
    "optimization/v3_measure.py",
    "runner/v3_worker.py",
    "runner/task_registry.py",
    "scripts/v3_compact_rule.py",
)


def eligible(root, t, s, start, draft):
    rejected = draft if draft != start[0] else None
    status = None
    if rejected:
        status = record(root, "g0", t, s)["implementations"][rejected]["status"]
        if status == "valid":
            raise ValueError("unexpected repair of valid G0")
    choices = screened(t, s, start, rejected, status)
    best = strong_first(t, s, start)
    return choices, best if best in choices else next(iter(choices), None)


def execute(root):
    if not __debug__ or PANEL != "transfer":
        raise ValueError("set HLK_V3_PANEL=transfer before launching Python")
    root = root.resolve()
    freeze(
        root / "design.json",
        dict(
            panel=PANEL,
            attempts=1,
            arms=["strong"],
            initial_seed=GENERATION_SEED,
            windows=3,
            delivery="strong",
            sources={p: sha((ROOT / p).read_bytes()) for p in FILES},
        ),
    )
    freeze(root / "mode.json", {"mode": "guarded"})
    freeze(
        root / "contract.json",
        dict(
            schema="bw1000-agent-v3-guarded",
            inputs=identity(),
            hardware=sha((root / "hardware.json").read_bytes()),
            seed=GENERATION_SEED,
            model={k: v for k, v in COMPACT_CONFIG["model"].items() if k != "base_url"},
        ),
    )
    draft = {
        t: propose(
            root, t, "generate", {s: menu(t, s) for s in rows}, {}, GENERATION_SEED - SEED, compact=True
        )
        for t, rows in ROWS.items()
    }
    freeze(root / "g0.json", draft)
    starts = initial(root)
    if {t: set(rows) for t, rows in starts.items()} != {t: set(rows) for t, rows in ROWS.items()}:
        raise RuntimeError("no correct initial version for at least one shape")
    job, intents = {}, {}
    for t, rows in starts.items():
        intents[t] = {}
        for s, start in rows.items():
            choices, p = eligible(root, t, s, start, draft[t][s])
            trial = [p, register(root, t, s, p, start[1])] if p else None
            intents[t][s] = dict(
                g0=start, strong=trial, singleton=len(choices) == 1, eligible=list(choices)
            )
            if trial:
                pair(job, t, s, start, trial)
    freeze(root / "intents.json", intents)
    run(root, "search", job)
    selected, job = select(root, intents, ("strong",))
    run(root, "final", job)
    from analysis.v3_compact import finish

    finish(root, starts, intents, selected, ("strong",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    execute(parser.parse_args().root)
