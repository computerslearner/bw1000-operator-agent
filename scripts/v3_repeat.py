"""Post-hoc one-attempt comparison on the frozen six points. Never changes the main selection."""

from pathlib import Path

from agent.v3 import context
from agent.v3_model import SEED, freeze, propose, read
from analysis.v3_results import audit_stages, costs
from optimization.v3_measure import compare, pair, register, run
from optimization.v3_policy import offered
from optimization.v3_space import FOCUS, sha


def study(main, root, prepare_only=False):
    root.mkdir(parents=True, exist_ok=True)
    hw = read(main / "hardware.json")
    freeze(root / "hardware.json", hw)
    freeze(root / "contract.json", read(main / "contract.json"))
    starts = read(main / "accepted.json")
    ids = [1, 2, 3]
    freeze(
        root / "design.json",
        dict(
            parent=sha((main / "accepted.json").read_bytes()),
            focus=FOCUS,
            seeds=[SEED + i for i in ids],
            first="original receipt",
            attempts=1,
            windows=3,
            rule="fixed first proposal, compare G0 and both retained versions directly",
            recovery="invalid proposal keeps G0; no retries",
            scope="post-hoc; identical G0 and first prompt",
        ),
    )
    cu = hw["hip_properties"]["compute_units"]
    results = []
    for n in ids:
        stage = f"seed{SEED + n}"
        job = {}
        decisions = {}
        for task, focus in FOCUS.items():
            facts, choices = {}, {}
            for sid, start in starts[task].items():
                state, choices[sid] = offered(task, sid, start, [], "adaptive", cu)
                facts[sid] = context(main, task, sid, start, [], cu, state)
            original = main / "requests/shared-round1" / task
            if n == 1:
                picks = read(original / "choices.json")
            else:
                phase = stage + "-round1"
                picks = propose(root, task, phase, choices, facts, n)
                new = read(root / "requests" / phase / task / "request.json")
                old = read(original / "request.json")
                if new.pop("seed") != SEED + n or old.pop("seed") != SEED + 1 or new != old:
                    raise ValueError("changed first-round request")
            decisions[task] = {}
            for sid in focus:
                p, original_id = starts[task][sid]
                base = [p, register(root, task, sid, p)]
                if original_id != base[1]:
                    raise ValueError("changed initial candidate")
                fixed = next(iter(offered(task, sid, base, [], "fixed", cu)[1]))
                arms = {"g0": base}
                for arm, q in [("fixed", fixed), ("model", picks[sid])]:
                    arms[arm] = [q, register(root, task, sid, q, base[1])] if q else base
                    pair(job, task, sid, base, arms[arm])
                # Also time both possible directions of fallback to the G0.
                pair(job, task, sid, arms["fixed"], arms["model"])
                pair(job, task, sid, arms["fixed"], base)
                decisions[task][sid] = arms
        freeze(root / (stage + ".json"), decisions)
        if prepare_only:
            continue
        run(root, stage, job)
        for task, rows in decisions.items():
            for sid, arms in rows.items():
                base = arms["g0"][0]
                entry = dict(seed=SEED + n, task=task, shape=sid, g0=base)
                for arm in ["fixed", "model"]:
                    p = arms[arm][0]
                    result = compare(root, stage, task, sid, base, p)
                    entry[arm] = dict(
                        attempt=p, result=result, kept=p if result["outcome"] == "confirmed" else base
                    )
                a, b = entry["fixed"]["kept"], entry["model"]["kept"]
                entry["direct"] = compare(root, stage, task, sid, a, b)
                results.append(entry)
        print(stage, "complete", flush=True)
    if prepare_only:
        return
    stats = audit_stages(root)
    freeze(root / "results.json", dict(**stats, usage=costs(root), rows=results))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    study(args.main.resolve(), args.output.resolve(), args.prepare)
