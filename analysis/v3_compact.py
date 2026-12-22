"""Verify V3 compact experiments offline; export public ratios without raw requests or inputs."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

from agent.v3_model import COMPACT_CONFIG, freeze, read
from analysis.v3_results import audit_stages, costs, require
from optimization.candidates import CandidateStore, task_contract_hash
from optimization.v3_measure import compare, record
from optimization.v3_policy import first_menu, strong_first
from optimization.v3_space import PANEL, ROWS, SPEC, menu, sha, source
from runner.contract import ROOT
from scripts.v3_compact_rule import ARMS, winner


def check_choice_request(root, phase, t, menus, seed):
    path = root / "requests" / phase / t
    if not menus:
        require(not path.exists(), "unbudgeted request")
        return {}
    req = read(path / "request.json")
    props = req["response_format"]["json_schema"]["schema"]["properties"]
    require(
        {k: v["enum"] for k, v in props.items()} == {s: list(m) for s, m in menus.items()},
        "menu mismatch",
    )
    require(
        req["seed"] == seed
        and all(req[k] == COMPACT_CONFIG["model"][k] for k in ("temperature", "max_tokens")),
        "changed sampling",
    )
    return read(path / "choices.json")


def audit_choices(root, starts, intents, arms):
    from agent.v3_runtime import GENERATION_SEED, eligible
    from optimization.v3_policy import geometry_first
    from optimization.v3_space import options
    from scripts.v3_initial_ablation import safe_draft, safe_plan

    guarded = read(root / "mode.json")["mode"] == "guarded"
    design = read(root / "design.json")
    initial_ablation = design.get("experiment") == "v3-03-initial-ablation"
    initial_arm = design.get("arm")
    gen = read(root / "g0.json")
    store = CandidateStore(root / "candidates")
    expected = set()
    for t, shapes in ROWS.items():
        require(set(shapes) == set(starts[t]) == set(intents[t]), "missing shape")
        if initial_ablation and initial_arm == "rule":
            require(not (root / "requests" / "generate" / t).exists(), "unbudgeted request")
            initial = {
                s: geometry_first(t, s, [p for p in options(t, s) if safe_plan(t, s, p)])
                for s in shapes
            }
        elif initial_ablation and initial_arm == "model":
            raw_initial = check_choice_request(
                root, "generate", t, {s: menu(t, s) for s in shapes}, design["initial_seed"]
            )
            require(safe_draft({t: raw_initial})[t] == gen[t], "changed precision quarantine")
            initial = gen[t]
            expected.add(("generate", t))
        else:
            initial = check_choice_request(
                root,
                "generate",
                t,
                {s: menu(t, s) for s in shapes},
                design.get("initial_seed", GENERATION_SEED if guarded else 731),
            )
            expected.add(("generate", t))
        require(initial == gen[t], "changed generation")
        menus = {s: first_menu(t, s, starts[t][s]) for s in shapes}
        if design.get("optimizer") == "model_first":
            menus = {
                s: {plan: meaning for plan, meaning in choices.items() if safe_plan(t, s, plan)}
                for s, choices in menus.items()
            }
        ask = {s: m for s, m in menus.items() if len(m) > 1 and "model" in arms}
        picks = check_choice_request(root, "compact-first", t, ask, 732)
        if ask:
            expected.add(("compact-first", t))
        h = task_contract_hash(t, SPEC)
        for s in shapes:
            item = intents[t][s]
            start = starts[t][s]
            stage = "g0" if initial[s] == start[0] else "repair"
            entry = record(root, stage, t, s)["implementations"][start[0]]
            require(
                entry["candidate"] == start[1] and entry["status"] == "valid" and start == item["g0"],
                "start",
            )
            if guarded:
                menus[s], best = eligible(root, t, s, start, initial[s])
                if initial_ablation:
                    menus[s] = {
                        plan: meaning
                        for plan, meaning in menus[s].items()
                        if safe_plan(t, s, plan)
                    }
                    best = best if best in menus[s] else next(iter(menus[s]), None)
                require(list(menus[s]) == item["eligible"], "rejected plan reintroduced")
            else:
                best = strong_first(t, s, start)
            require(item["singleton"] == (len(menus[s]) == 1), "incorrect singleton")
            for k in arms:
                p = best if k == "strong" else (picks[s] if s in ask else next(iter(menus[s])))
                trial = item[k]
                if p is None:
                    require(
                        trial is None and (k == "model" or (guarded and not menus[s])),
                        "unreported rejection",
                    )
                    continue
                require(trial[0] == p and p in menus[s], "incorrect policy")
                obj = store.load(trial[1], task_key=t, task_hash=h)
                require(
                    obj.manifest["parent_id"] == start[1]
                    and obj.files == {"kernel.py": source(t, s, p).encode()},
                    "changed parent",
                )
                require(
                    record(root, "search", t, s)["implementations"][p]["candidate"] == trial[1],
                    "wrong execution",
                )
    paths = list((root / "requests").glob("*/*/request.json"))
    require({(p.parent.parent.name, p.parent.name) for p in paths} == expected, "request count")


def compute(root, starts, intents, selected, arms):
    design = read(root / "design.json")
    require(PANEL == "transfer" and design["panel"] == PANEL and design["attempts"] == 1, "wrong suite")
    require(
        all(sha((ROOT / name).read_bytes()) == digest for name, digest in design["sources"].items()),
        "implementation changed",
    )
    stats = audit_stages(root)
    stats["usage"] = costs(root)
    audit_choices(root, starts, intents, arms)
    result = {k: {} for k in arms}
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        [
            "task",
            "id",
            "shape",
            "comparison",
            "left",
            "right",
            "decision",
            "median",
            "gate",
            "wall1",
            "wall2",
            "wall3",
        ]
    )
    counts = {}
    ratios = {}
    for t, shapes in ROWS.items():
        for k in arms:
            result[k][t] = {}
        for s, row in shapes.items():
            entry = intents[t][s]
            start = starts[t][s]

            def report(stage, label, left, right):
                verdict = (
                    compare(root, stage, t, s, left, right) if right else {"outcome": "invalid_choice"}
                )
                out.writerow(
                    [
                        t,
                        s,
                        "x".join(map(str, row["values"])),
                        label,
                        left,
                        right,
                        verdict["outcome"],
                        verdict.get("median"),
                        verdict.get("gate"),
                        *verdict.get("ratios", [None] * 3),
                    ]
                )
                counts.setdefault(label, Counter())[verdict["outcome"]] += 1
                if "median" in verdict:
                    ratios.setdefault(label, []).append(verdict["median"])
                return verdict

            for k in arms:
                trial = entry[k]
                report("search", k + "_attempt", start[0], trial[0] if trial else None)
                pick = winner(root, "search", t, s, start, trial)
                require(selected[t][s][k] == pick, "changed selection")
                report("final", k + "_selection", start[0], pick[0])
                release = winner(root, "final", t, s, start, pick)
                result[k][t][s] = release
                report("final", k + "_release", start[0], release[0])
                reference = report("final", "torch_to_" + k, "torch", release[0])
                require(len(reference.get("ratios", [])) == 3, "release not verified")
                for w in range(3):
                    item = record(root, "final", t, s, w)["implementations"][release[0]]
                    require(
                        item["candidate"] == release[1] and item["status"] == "valid", "wrong delivery"
                    )
            if "model" in arms and "strong" in arms:
                a, b = (selected[t][s][k][0] for k in ARMS)
                report("final", "strong_to_model_selection", a, b)
                if t == "matmul_bias_silu_v1" and "halfmm_64_64_32" in menu(t, s):
                    report("ablation", "same_tile_operands", "mmac_64_64_32", "halfmm_64_64_32")
    data = stream.getvalue().encode("utf8")
    stats.update(
        csv_sha256=sha(data),
        counts=counts,
        averages={k: {"n": len(v), "geomean": geometric_mean(v)} for k, v in ratios.items()},
    )
    return result, data, stats


def finish(root, starts, intents, selected, arms):
    result, data, stats = compute(root, starts, intents, selected, arms)
    path = root / "results.csv"
    if path.exists():
        require(path.read_bytes() == data, "CSV changed")
    else:
        path.write_bytes(data)
    freeze(root / "audit.json", stats)
    for k in arms:
        freeze(root / ("release.json" if k == "strong" else "model_release.json"), result[k])
    print("verified", stats["csv_sha256"], flush=True)


def replay(root):
    mode = read(root / "mode.json")["mode"]
    require(mode in ("study", "rule", "guarded"), "unknown mode")
    arms = ARMS if mode == "study" else ("strong",)
    result, data, stats = compute(
        root,
        read(root / "accepted.json"),
        read(root / "intents.json"),
        read(root / "selection.json"),
        arms,
    )
    require(
        (root / "results.csv").read_bytes() == data and stats == read(root / "audit.json"),
        "replay mismatch",
    )
    for k in arms:
        require(
            read(root / ("release.json" if k == "strong" else "model_release.json")) == result[k],
            "changed release",
        )
    print("verified", stats["csv_sha256"])


def compare_delivery(root, output):
    """A fresh comparison of both post-rollback manifests. Never changes the selected programs."""
    from optimization.v3_delivery import dispatch
    from optimization.v3_measure import pair, register, run

    if output == root or read(root / "mode.json")["mode"] != "study":
        raise ValueError("separate delivery comparison requires two arms")
    for name in ("hardware.json", "contract.json"):
        freeze(output / name, read(root / name))
    starts = read(root / "accepted.json")
    job = {}
    plans = {}
    for t, rows in ROWS.items():
        for s, row in rows.items():
            entries = []
            initial, cid = starts[t][s]
            for version in ("release", "model_release"):
                _, p, obj = dispatch(root, t, row["values"], version=version)
                entries.append([p, obj.id])
            plans[t, s] = entries
            if entries[0] == entries[1]:
                continue
            require(register(output, t, s, initial) == cid, "different parent")
            for p, key in entries:
                if p != initial:
                    require(register(output, t, s, p, cid) == key, "different program")
            pair(job, t, s, *entries)
    run(output, "delivery", job)
    stats = audit_stages(output)
    report = []
    for (t, s), ((a, _), (b, _)) in plans.items():
        report.append(dict(task=t, id=s, strong=a, model=b, **compare(output, "delivery", t, s, a, b)))
    freeze(output / "audit.json", dict(**stats, rows=report))
    print(Counter(x["outcome"] for x in report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare-delivery", type=Path)
    args = parser.parse_args()
    replay(args.root.resolve())
    if args.compare_delivery:
        compare_delivery(args.root.resolve(), args.compare_delivery.resolve())
