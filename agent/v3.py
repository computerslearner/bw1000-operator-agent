"""Run or resume the BW1000 V3 development protocol in one isolated evidence directory."""

import argparse
from pathlib import Path

from agent.v3_model import freeze, generate, propose, read
from optimization.v3_measure import compare, initial, pair, record, register, run
from optimization.v3_policy import diagnose, offered, selected
from optimization.v3_space import FOCUS, ROWS, family


def context(root, task, sid, start, history, cu, state):
    first = "g0" if read(root / "g0.json")[task][sid] == start[0] else "repair"
    base = record(root, first, task, sid)
    parent = selected(start, history)[0]
    stage = next((x["stage"] for x in reversed(history) if x["result"]["outcome"] == "confirmed"), first)
    report = record(root, stage, task, sid)["implementations"][parent]
    return diagnose(parent, report, base["timings"]["torch--" + start[0]], history, cu, state)


def prepare(root, starts, histories, n):
    job = {}
    steps = []
    cu = read(root / "hardware.json")["hip_properties"]["compute_units"]
    stage = f"round{n}"
    for task, rows in starts.items():
        focus = FOCUS.get(task, ())
        for arm in ["adaptive", "fixed"] if n == 1 else ["strict", "adaptive", "fixed"]:
            ids = rows if n == 1 and arm == "adaptive" else focus
            facts, choices, states = {}, {}, {}
            for sid in ids:
                start = rows[sid]
                trail = histories[task][sid][arm]
                state, allowed = offered(task, sid, start, trail, arm, cu)
                if not allowed:
                    continue
                states[sid], choices[sid] = state, allowed
                facts[sid] = context(root, task, sid, start, trail, cu, state)
            if not choices:
                continue
            phase = ("shared" if n == 1 and arm == "adaptive" else arm) + "-" + stage
            picks = (
                {s: next(iter(m)) for s, m in choices.items()}
                if arm == "fixed"
                else propose(root, task, phase, choices, facts, n)
            )
            for sid, plan in picks.items():
                start = rows[sid]
                parent = selected(start, histories[task][sid][arm])
                trial = None
                if plan:
                    trial = [plan, register(root, task, sid, plan, parent[1])]
                    pair(job, task, sid, parent, trial)
                arms = [arm]
                if n == 1 and arm == "adaptive" and sid in focus:
                    arms.append("strict")
                steps.append(
                    (
                        task,
                        sid,
                        arms,
                        dict(
                            stage=stage,
                            phase=phase,
                            state=states[sid],
                            parent=parent,
                            trial=trial,
                            cross_family=bool(plan and family(parent[0]) != family(plan)),
                        ),
                    )
                )
    return job, steps


def search(root, starts):
    histories = {
        t: {
            s: {
                a: []
                for a in (["adaptive", "fixed", "strict"] if s in FOCUS.get(t, ()) else ["adaptive"])
            }
            for s in rows
        }
        for t, rows in starts.items()
    }
    for n in range(1, 4):
        job, steps = prepare(root, starts, histories, n)
        stage = f"round{n}"
        freeze(root / (stage + "-intents.json"), steps)
        run(root, stage, job)
        for t, s, arms, step in steps:
            trial = step["trial"]
            step["result"] = (
                compare(root, stage, t, s, step["parent"][0], trial[0])
                if trial
                else {"outcome": "invalid_choice"}
            )
            for arm in arms:
                histories[t][s][arm].append(step)
        freeze(root / (stage + "-history.json"), histories)
        print(stage, "complete", len(steps), "decisions", flush=True)
    return histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--qualify-to",
        type=Path,
        help="Run the transfer pipeline and publish a separate precision-checked bundle",
    )
    parser.add_argument("--stop-after", choices=["generate", "initial", "search", "full"], default="full")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("assertions must be enabled")
    root = args.directory.resolve()
    if args.qualify_to is not None:
        from agent.v3_qualify import qualify
        from agent.v3_runtime import execute

        output = args.qualify_to.resolve()
        if args.stop_after != "full" or output == root:
            parser.error("qualification requires a full run and a separate output path")
        execute(root)
        qualify(root, output)
        return
    from optimization.v3_space import PANEL

    if PANEL != "dev":
        parser.error("use --qualify-to on the transfer panel or unset HLK_V3_PANEL for legacy V3")
    generate(root)
    if args.stop_after == "generate":
        return
    starts = initial(root)
    if {t: set(s) for t, s in starts.items()} != {t: set(s) for t, s in ROWS.items()}:
        raise RuntimeError("G0 coverage incomplete after one repair")
    if args.stop_after == "initial":
        return
    histories = search(root, starts)
    if args.stop_after == "search":
        return
    from analysis.v3_results import finish

    finish(root, starts, histories)


if __name__ == "__main__":
    main()
