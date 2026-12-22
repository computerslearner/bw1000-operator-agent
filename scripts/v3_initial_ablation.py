"""Compare deterministic and model-generated G0 under the same rule optimizer."""

import argparse
from pathlib import Path

from agent.v3_model import COMPACT_CONFIG, SEED, freeze, propose, sha
from agent.v3_recovery import screened
from optimization.v3_measure import initial, pair, record, register, run
from optimization.v3_policy import geometry_first, strong_first
from optimization.v3_space import PANEL, ROWS, identity, menu, options
from runner.contract import ROOT
from scripts.v3_compact_rule import select

GENERATOR_FILES = (
    "agent/v3_recovery.py",
    "agent/v3_model.py",
    "optimization/v3_policy.py",
    "optimization/v3_space.py",
    "optimization/v3_measure.py",
    "runner/v3_worker.py",
    "runner/task_registry.py",
    "scripts/v3_compact_rule.py",
    "scripts/v3_initial_ablation.py",
)


def rule_g0():
    return {
        task: {
            sid: geometry_first(
                task, sid, [p for p in options(task, sid) if safe_plan(task, sid, p)]
            )
            for sid in rows
        }
        for task, rows in ROWS.items()
    }


def safe_plan(task, sid, plan):
    """Apply the V3-02 precision quarantine before a study can be measured."""
    width = ROWS[task][sid]["values"][-1]
    return not plan.startswith("halfmm_") and not (
        plan.startswith("grouped_") and width > 4096
    )


def safe_draft(draft):
    result = {}
    for task, rows in draft.items():
        result[task] = {}
        for sid, plan in rows.items():
            if plan.startswith("halfmm_"):
                plan = plan.replace("halfmm_", "mmac_", 1)
            if plan.startswith("grouped_") and ROWS[task][sid]["values"][-1] > 4096:
                plan = "tiled_64_256"
            result[task][sid] = plan
    return result


def model_g0(root, seed):
    return {
        task: propose(
            root,
            task,
            "generate",
            {sid: menu(task, sid) for sid in rows},
            {},
            seed - SEED,
            compact=True,
        )
        for task, rows in ROWS.items()
    }


def eligible(root, task, sid, start, draft):
    rejected = draft if draft != start[0] else None
    status = None
    if rejected:
        status = record(root, "g0", task, sid)["implementations"][rejected]["status"]
    choices = {
        plan: meaning
        for plan, meaning in screened(task, sid, start, rejected, status).items()
        if safe_plan(task, sid, plan)
    }
    candidate = strong_first(task, sid, start)
    return choices, candidate if candidate in choices else next(iter(choices), None)


def execute(root, arm, seed):
    if PANEL != "transfer" or not __debug__:
        raise ValueError("use HLK_V3_PANEL=transfer with assertions enabled")
    root = Path(root).resolve()
    freeze(
        root / "design.json",
        dict(
            panel=PANEL,
            experiment="v3-03-initial-ablation",
            arm=arm,
            attempts=1,
            initial_seed=seed,
            optimizer="strong_first",
            windows=3,
            sources={p: sha((ROOT / p).read_bytes()) for p in GENERATOR_FILES},
        ),
    )
    freeze(root / "mode.json", {"mode": "guarded"})
    freeze(
        root / "contract.json",
        dict(
            schema="bw1000-agent-v3-initial-ablation",
            inputs=identity(),
            hardware=sha((root / "hardware.json").read_bytes()),
            seed=seed,
            arm=arm,
            model={k: v for k, v in COMPACT_CONFIG["model"].items() if k != "base_url"},
        ),
    )
    raw_draft = rule_g0() if arm == "rule" else model_g0(root, seed)
    freeze(root / "g0-raw.json", raw_draft)
    draft = safe_draft(raw_draft)
    freeze(root / "g0.json", draft)
    starts = initial(root)
    if {task: set(rows) for task, rows in starts.items()} != {
        task: set(rows) for task, rows in ROWS.items()
    }:
        raise RuntimeError("no correct initial version for at least one shape")
    job, intents = {}, {}
    for task, rows in starts.items():
        intents[task] = {}
        for sid, start in rows.items():
            choices, plan = eligible(root, task, sid, start, draft[task][sid])
            trial = [plan, register(root, task, sid, plan, start[1])] if plan else None
            intents[task][sid] = dict(
                g0=start, strong=trial, singleton=len(choices) == 1, eligible=list(choices)
            )
            if trial:
                pair(job, task, sid, start, trial)
    freeze(root / "intents.json", intents)
    run(root, "search", job)
    selected, job = select(root, intents, ("strong",))
    run(root, "final", job)
    from analysis.v3_compact import finish

    finish(root, starts, intents, selected, ("strong",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=("rule", "model"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    execute(args.root, args.arm, args.seed)
