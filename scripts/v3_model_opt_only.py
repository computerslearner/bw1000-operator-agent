"""Run one additional model-optimization arm from a frozen safe model G0."""

import argparse
import json
from pathlib import Path

from agent.v3 import context
from agent.v3_model import freeze, propose, read, sha
from optimization.v3_measure import pair, register, run
from optimization.v3_policy import first_menu
from optimization.v3_space import PANEL, ROWS, menu
from runner.contract import ROOT
from scripts.v3_compact_rule import select
from scripts.v3_initial_ablation import safe_plan


FILES = (
    "agent/v3.py",
    "agent/v3_model.py",
    "optimization/v3_policy.py",
    "optimization/v3_space.py",
    "optimization/v3_measure.py",
    "runner/v3_worker.py",
    "runner/task_registry.py",
    "scripts/v3_compact_rule.py",
    "scripts/v3_initial_ablation.py",
    "scripts/v3_model_opt_only.py",
)


def execute(root, parent):
    if PANEL != "transfer" or not __debug__:
        raise ValueError("use HLK_V3_PANEL=transfer with assertions enabled")
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root == parent or read(parent / "design.json").get("arm") != "model":
        raise ValueError("parent must be a frozen model initial arm")
    for name in (
        "hardware.json",
        "contract.json",
        "g0.json",
        "g0-raw.json",
        "accepted.json",
        "candidates",
        "generated",
        "requests",
        "stages/g0",
        "stages/repair",
    ):
        source = parent / name
        target = root / name
        if source.is_dir():
            import shutil

            if not target.exists():
                shutil.copytree(source, target)
        elif source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    parent_design = read(parent / "design.json")
    freeze(
        root / "design.json",
        dict(
            **parent_design,
            experiment="v3-03-initial-ablation",
            arm="model",
            optimizer="model_first",
            parent=str(parent),
            sources={p: sha((ROOT / p).read_bytes()) for p in FILES},
        ),
    )
    freeze(root / "mode.json", {"mode": "guarded"})
    starts = read(root / "accepted.json")
    cu = read(root / "hardware.json")["hip_properties"]["compute_units"]
    intents, job = {}, {}
    for task, rows in starts.items():
        menus = {
            sid: {
                plan: meaning
                for plan, meaning in first_menu(task, sid, start).items()
                if safe_plan(task, sid, plan)
            }
            for sid, start in rows.items()
        }
        ask = {sid: choices for sid, choices in menus.items() if len(choices) > 1}
        facts = {
            sid: context(root, task, sid, rows[sid], [], cu, "explore") for sid in ask
        }
        picks = propose(root, task, "compact-first", ask, facts, 1, compact=True) if ask else {}
        intents[task] = {}
        for sid, start in rows.items():
            plan = picks[sid] if sid in ask else next(iter(menus[sid]), None)
            if plan not in menus[sid]:
                plan = next(iter(menus[sid]), None)
            trial = [plan, register(root, task, sid, plan, start[1])] if plan else None
            intents[task][sid] = dict(
                g0=start, strong=None, model=trial, singleton=len(menus[sid]) == 1,
                eligible=list(menus[sid]),
            )
            if trial:
                pair(job, task, sid, start, trial)
    freeze(root / "intents.json", intents)
    run(root, "search", job)
    selected, final_job = select(root, intents, ("model",))
    run(root, "final", final_job)
    from analysis.v3_compact import finish

    finish(root, starts, intents, selected, ("model",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    execute(args.root, args.parent)
