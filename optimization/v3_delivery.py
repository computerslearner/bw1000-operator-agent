"""Select shape-specific TileLang builds from the checked V3 candidate store."""

from pathlib import Path

from agent.v3_model import freeze, read
from optimization.candidates import CandidateStore, task_contract_hash
from optimization.v3_measure import compare, pair, register, run
from optimization.v3_policy import selected
from optimization.v3_space import ROWS, SPEC, source


def dispatch(root, task, axes, *, version="release"):
    root = Path(root)
    if version not in {"release", "model_release", "selection", "pending"}:
        raise ValueError("unknown manifest")
    sid = next((s for s, r in ROWS[task].items() if tuple(r["values"]) == tuple(axes)), None)
    if sid is None or any(type(x) is not int for x in axes):
        raise ValueError("unregistered geometry")
    plan, cid = read(root / (version + ".json"))[task][sid]
    candidate = CandidateStore(root / "candidates").load(
        cid, task_key=task, task_hash=task_contract_hash(task, SPEC)
    )
    if candidate.files != {"kernel.py": source(task, sid, plan).encode()}:
        raise ValueError("unexpected candidate code")
    return sid, plan, candidate


def build(root, task, *axes, version="release", research=False):
    """Compile once outside the measured region, then call the returned kernel with *inputs, out."""
    from runner.compiler import load_candidate

    mode = Path(root) / "mode.json"
    if not research and mode.exists() and read(mode)["mode"] in {"guarded", "study", "rule"}:
        raise ValueError("intermediate study output: use the qualified bundle or explicit research mode")
    _, plan, candidate = dispatch(root, task, axes, version=version)
    if plan.startswith("halfmm_") and not research:
        raise ValueError("halfmm is research-only after numeric violations on additional inputs")
    if plan.startswith("grouped_") and axes[-1] > 4096 and not research:
        raise ValueError("grouped long reductions are research-only after numeric violations")
    return load_candidate(candidate.directory / "source/kernel.py").build(*axes)


def alternatives(start, arms):
    a = arms["adaptive"]
    return dict(
        g0=start, first=selected(start, a[:1]), **{k: selected(start, v) for k, v in arms.items()}
    )


def final_job(root, starts, histories):
    choices = {
        t: {s: selected(start, histories[t][s]["adaptive"]) for s, start in rows.items()}
        for t, rows in starts.items()
    }
    freeze(root / "selection.json", choices)
    job = {}
    for t, rows in starts.items():
        for s, start in rows.items():
            arms = histories[t][s]
            ref = alternatives(start, arms)
            sid, p, c = dispatch(root, t, ROWS[t][s]["values"], version="selection")
            if sid != s or [p, c.id] != ref["adaptive"]:
                raise ValueError("inconsistent selection")
            final = [p, c.id]
            pair(job, t, s, None, final)
            pair(job, t, s, start, final)
            if "strict" in arms:
                for k in ["first", "fixed", "strict"]:
                    pair(job, t, s, ref[k], final)
                    pair(job, t, s, start, ref[k])
                pair(job, t, s, ref["fixed"], ref["strict"])
    return job


def validate(root, starts, histories):
    run(root, "final", final_job(root, starts, histories))
    release = {}
    for t, rows in starts.items():
        release[t] = {}
        for s, start in rows.items():
            pick = selected(start, histories[t][s]["adaptive"])
            ok = compare(root, "final", t, s, start[0], pick[0])["outcome"] == "confirmed"
            release[t][s] = pick if ok else start
    return release


def fallback_job(root, starts, histories):
    """A separate diagnostic study for a missing first proposal. Never enters selection."""
    from optimization.v3_policy import offered

    job = {}
    cu = read(root / "hardware.json")["hip_properties"]["compute_units"]
    for t, rows in starts.items():
        for s, start in rows.items():
            if not histories[t][s]["adaptive"][0]["trial"]:
                _, plans = offered(t, s, start, [], "adaptive", cu)
                p = next(iter(plans))
                pair(job, t, s, start, [p, register(root, t, s, p, start[1])])
    return job
