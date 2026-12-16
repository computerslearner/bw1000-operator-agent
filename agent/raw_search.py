"""Three-turn matched raw-source study, run under runner.device_pool."""
import argparse
from pathlib import Path

from agent.advisor import Advisor
from agent.body_search import check
from agent.exploration import graph, profiles
from agent.generation import read
from agent.inherited_search import checked_pair, timing
from agent.matrix_sweep import freeze, source
from agent.source_scoring import bound, receipt
from agent.study_search import apply, frame
from agent.v2_suite import CONFIG, service
from analysis.body_results import compare
from optimization.matrix_proposal import compiler_error
from optimization.exploration_policy import initial, plan_edit, render as schedule

if __package__:
    from . import raw_edit, raw_verify
else:
    import raw_edit
    import raw_verify


def propose(folder, payload):
    actions = ["REWRITE", "MEMORY", "SCHEDULE"]
    if payload["round"] > 1:
        actions.extend(["BRANCH", "REPAIR"])
    if payload["round"] == 3:
        actions.append("STOP")
    props = dict(action=dict(type="string", enum=actions),
                 hypothesis=dict(type="string"), body=dict(type="string"))
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    advisor = Advisor(dict(read(CONFIG)["model"], max_tokens=3072, thinking_token_budget=384,
                           compact_vllm_json=True), system=raw_edit.SYSTEM, response_schema=schema)
    if (folder / "request.json").exists():
        state = read(folder / "request-state.json")
        if (state["status"] not in ("parsed", "invalid_response")
                or read(folder / "request.json") != advisor.request_data(payload)
                or any(receipt(folder / (k+".json"))["sha256"] != state[k+"_sha256"]
                       for k in ("request", "response"))):
            raise RuntimeError("unknown or changed request")
        return advisor.parse_response((folder / "response.json").read_bytes(),
                                      (folder / "request.json").stat().st_size)[0]
    with service(CONFIG, str(folder)):
        return advisor.propose(payload, folder, 600)[0]


def evaluate(t, folder, cid, graphs, history):
    row = dict(candidate=cid, phase="compile")
    try:
        proof, data, actual = t.measure(folder, "test", cid)
    except RuntimeError:
        log = folder / "test-1" / ("compile-"+cid) / "process.log"
        if not log.is_file() or b"Traceback" not in log.read_bytes():
            raise
        return dict(row, error=compiler_error(log.read_text(errors="replace")), log=receipt(log))
    row["evaluation"] = proof
    if data["status"] != "provisional_pass":
        return dict(row, phase="correctness", error="failed numerical or boundary checks")
    target = t.target
    if any(actual[k] != graphs[t.g0][k] for k in t.dims if k != target):
        return dict(row, phase="scope", error="non-target graph changed")
    previous = [t.g0] + [v["candidate"] for v in history if v["phase"] == "timed"]
    if any(actual[target] == graphs[k][target] for k in previous):
        return dict(row, phase="duplicate", error="same device graph")
    graphs[cid] = actual
    calls = graph(t, cid, actual[target])["calls"]
    pair = checked_pair(t, folder, "challenge", t.g0, cid)
    fields = pair["summary"]["shapes"][target]
    return dict(row, phase="timed", graph=actual[target], pair=pair["report"],
                torch=timing(data)[target], metrics=dict(wall_vs_g0=fields["speedup"],
                kernel_vs_g0=None, lds_bytes=[x["shared"] for x in calls]),
                iqr=max(fields[s]["relative_iqr"] for s in ("candidate", "reference")))


def step(t, folder, history, feedback, graphs):
    folder.mkdir(exist_ok=True, parents=True)
    raw = source(t, t.g0)
    dims = t.dims[t.target]
    fused = t.task == "matmul_bias_silu_v1"
    payload = raw_edit.packet(raw, dims, fused, history, feedback)
    row = dict(phase="parse")
    try:
        proposal = propose(folder, payload)
        if (not isinstance(proposal, dict) or set(proposal) != {"body", "hypothesis", "action"}
                or not all(isinstance(v, str) for v in proposal.values())):
            raise ValueError("invalid proposal")
        row.update(proposal)
        if row["action"] == "STOP":
            return dict(row, phase="stop")
        text = raw_edit.render(raw, dims, fused, row["body"], gfx936_alias=True)
        row["controller_mmac_alias"] = "T.import_source(" in text[len(raw):]
        if any(text == h.get("rendered") for h in history):
            return dict(row, phase="duplicate", error="identical source")
        cid = apply(t, t.g0, raw, text)
    except (ValueError, SyntaxError) as e:
        return dict(row, error=str(e)[:240])
    row.update(evaluate(t, folder, cid, graphs, history))
    row["rendered"] = text
    if row["phase"] == "timed" and not history:
        row["profiles"], ratio = profiles(t, folder, [t.g0, cid], graphs)
        row["metrics"]["kernel_vs_g0"] = ratio
    return row


def best(t, rows):
    good = [r for r in rows if r["phase"] == "timed" and r["iqr"] <= .10
            and r["metrics"]["wall_vs_g0"] > 1]
    return max(good, key=lambda r: r["metrics"]["wall_vs_g0"])["candidate"] if good else t.g0


def controls(t, key, registered, graphs):
    raw = source(t, t.g0)
    dims = t.dims[t.target]
    base = frame(key, raw, registered, dims)
    root = initial(key, base, dims)
    candidates = []
    seen = {root.identity}
    for i, axis in enumerate(("F", "TILE", "BK", "TILE")):
        work = t.out / f"fixed-{i}"
        work.mkdir(exist_ok=True)
        text = base
        if axis != "F":
            change = dict(launch=axis, body="", hypothesis="fixed schedule")
            root, _ = plan_edit(key, dims, root, change, seen)
            seen.add(root.identity)
            text = schedule(key, base, dims, root)
        row = evaluate(t, work, apply(t, t.g0, raw, text), graphs, candidates)
        freeze(work / "result.json", row)
        if axis == "F" and row["phase"] != "timed":
            raise ValueError("unavailable strong baseline")
        candidates.append(row)
    return candidates[0]["candidate"], best(t, candidates[1:])


def run(root, name, plan):
    t, registered = raw_verify.trial(root / "check", name, plan)
    verified = read(t.out / "verified.json")
    row = plan["starts"][name]
    if verified["candidate"] != t.g0 or verified["graphs"] != row["graphs"]:
        raise ValueError("changed handoff")
    t.out = root / "search" / name
    (t.out / "admissions").mkdir(parents=True, exist_ok=True)
    t.base = read(bound(verified["evaluation"]))
    t.state["spec"]["baseline"] = verified["evaluation"]
    t.state["candidates"][t.g0]["evaluation"] = verified["evaluation"]
    graphs = {t.g0: verified["graphs"]}
    ids = {"G0": t.g0}
    def turn(arm, i, history):
        work = t.out / arm / str(i)
        result = step(t, work, history, arm == "A3", graphs)
        freeze(work / "turn.json", result)
        print(name, arm, i, result["phase"], result.get("torch"), flush=True)
        return result
    first = turn("shared", 1, [])
    ids["R1"] = best(t, [first])
    order = ("A3", "B3") if plan["panel"].index(name) % 2 == 0 else ("B3", "A3")
    for arm in order:
        history = [first]
        for i in (2, 3):
            if history[-1]["phase"] == "stop":
                break
            history.append(turn(arm, i, history))
        ids[arm] = best(t, history)
    if not any(read(f)["phase"] == "timed" for f in t.out.glob("*/*/turn.json")):
        freeze(t.out / "stop.json", dict(reason="no valid new graph", ids=ids))
        return False
    ids["F"], ids["S3"] = controls(t, row["key"], registered, graphs)
    pairs = {}
    seen = {}
    for a, b in (("R1","A3"), ("B3","A3"), ("G0","R1"), ("G0","F"),
                 ("G0","A3"), ("F","A3"), ("S3","A3")):
        x, y = ids[a], ids[b]
        label = a+"-vs-"+b
        if graphs[x][t.target] == graphs[y][t.target]:
            pairs[label] = dict(status="same_graph")
            continue
        if (x, y) not in seen:
            seen[x, y] = check(t, t.out / label, x, y)
        value = seen[x, y]
        decision = compare(value, x, y, t.target, t.pci)
        pairs[label] = dict(status=decision["status"], comparison=value)
    win = first["phase"] == "timed" and all(pairs[k]["status"] == "gain"
                                            for k in ("R1-vs-A3", "B3-vs-A3"))
    freeze(t.out / "result.json", dict(ids=ids, pairs=pairs, win=win, formal_performance_eligible=False))
    return True


def main(root):
    plan = read(root / "audit.json")
    if plan != read(root / "check/audit.json"):
        raise ValueError("audit mismatch")
    # Completed or explicitly stopped starts remain part of the original cohort.
    excluded = [name for name in plan["panel"] if (root / "search" / name / "stop.json").exists()]
    freeze(root / "round-protocol.json", dict(audit=receipt(root / "audit.json"), model=receipt(CONFIG),
           code=[receipt(Path(m)) for m in (__file__, raw_edit.__file__, raw_verify.__file__)],
           panel=plan["panel"], max_calls=30, max_fixed=18, formal_performance_eligible=False))
    for name in plan["panel"]:
        if name in excluded or (root / "search" / name / "result.json").exists():
            continue
        if not run(root, name, plan):
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(cli.parse_args().root.resolve())
