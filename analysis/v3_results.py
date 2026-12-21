"""Independent replay of measurements, accepted candidates, model cost and outcomes."""

import csv
import io
from collections import Counter
from pathlib import Path
from statistics import median

from agent.advisor import Advisor
from agent.v3_model import CONFIG, accepted_choices, freeze, read
from optimization.candidates import CandidateStore, task_contract_hash
from optimization.v3_delivery import alternatives, dispatch, fallback_job, validate
from optimization.v3_measure import compare, pair, record, run
from optimization.v3_policy import offered, selected
from optimization.v3_space import FOCUS, ROWS, SPEC, geometry, identity, sha, source


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_stages(root):
    contract = read(root / "contract.json")
    require(
        contract["inputs"] == identity()
        and contract["hardware"] == sha((root / "hardware.json").read_bytes()),
        "contract",
    )
    pci = read(root / "hardware.json")["device"]["pci_bus_id"].lower()
    store = CandidateStore(root / "candidates")
    inputs = {}
    processes = {}
    failures = Counter()
    for path in sorted((root / "stages").glob("*/job.json")):
        stage = path.parent.name
        job = read(path)
        processes[stage] = []
        for w in range(1 if stage in ("g0", "repair") else 3):
            base = path.parent / f"w{w}"
            meta = read(base / "done.json")
            archive = read(base / "device.dispatch.json")
            dev = read(base / "device.json")
            require(
                meta["job"] == sha(path.read_bytes())
                and meta["pci"].lower() == pci == archive["selected_pci_bus_id"].lower()
                and archive["returncode"] == 0
                and dev["selected"]["pci_bus_id"].lower() == pci,
                "placement",
            )
            require(
                len(dev["observations"]) == 8
                and all(len(a["samples"]) >= 5 for a in dev["observations"]),
                "device inventory",
            )
            processes[stage].append([meta["pid"], meta["end"] - meta["start"]])
            for t, rows in job.items():
                h = task_contract_hash(t, SPEC)
                for s, spec in rows.items():
                    d = base / t / s
                    rec = read(d / "result.json")
                    require(
                        inputs.setdefault((t, s), rec["inputs"]) == rec["inputs"]
                        and rec["contract"] == h,
                        "changed inputs",
                    )
                    for p, cid in spec["candidates"].items():
                        item = rec["implementations"][p]
                        obj = store.load(cid, task_key=t, task_hash=h)
                        expected = source(t, s, p).encode()
                        require(
                            obj.files == {"kernel.py": expected}
                            and item["source"] == sha(expected)
                            and item["candidate"] == cid
                            and item["manifest"] == obj.manifest_sha256
                            and item["layout"] == geometry(t, s, p),
                            "candidate",
                        )
                        if item["status"] != "valid":
                            failures[item["status"]] += 1
                            continue
                        require(sha((d / (p + ".hip")).read_bytes()) == item["hip"], "changed HIP")
                        checks = item["checks"]
                        require(
                            all(c["status"] == "provisional_pass" for c in checks)
                            and {c["case"] for c in checks if c["check"] == "check_call"}
                            == set(rec["inputs"])
                            and len(rec["inputs"]) >= 2
                            and any(c["check"] == "check_lifecycle" for c in checks),
                            "checks",
                        )
                    for key, entry in rec["timings"].items():
                        if "digest" in entry:
                            raw = (d / (key + ".json")).read_bytes()
                            require(sha(raw) == entry["digest"], "changed timing file")
        require(len({x[0] for x in processes[stage]}) == len(processes[stage]), "reused process")
        if stage not in ("g0", "repair"):
            for t, rows in job.items():
                for s, spec in rows.items():
                    for a, b in spec["pairs"]:
                        compare(root, stage, t, s, a, b)
    return dict(workers=processes, failed_implementations=dict(failures))


def costs(root):
    totals = {}
    for path in sorted((root / "requests").glob("*/*/request-state.json")):
        state = read(path)
        for key in ("request", "response"):
            require(
                sha((path.parent / (key + ".json")).read_bytes()) == state[key + "_sha256"],
                "changed " + key,
            )
        request = read(path.parent / "request.json")
        props = request["response_format"]["json_schema"]["schema"]["properties"]
        choices = {s: v["enum"] for s, v in props.items() if s != "reason"}
        obj = {}
        if state["status"] == "parsed":
            obj, _ = Advisor(CONFIG["model"]).parse_response(
                (path.parent / "response.json").read_bytes(),
                (path.parent / "request.json").stat().st_size,
            )
        require(
            accepted_choices(obj, choices) == read(path.parent / "choices.json"), "changed model choices"
        )
        usage = read(path.parent / "response.json").get("usage") or state.get("usage", {})
        stats = totals.setdefault(path.parent.parent.name, Counter())
        stats.update(
            calls=1,
            seconds=state["seconds"],
            tokens=usage.get("total_tokens") or 0,
            missing_usage=int(not usage.get("total_tokens")),
            invalid=int(state["status"] != "parsed"),
        )
    return totals


def audit_history(root, starts, histories):
    store = CandidateStore(root / "candidates")
    cu = read(root / "hardware.json")["hip_properties"]["compute_units"]
    for t, rows in ROWS.items():
        for s in rows:
            start = starts[t][s]
            generated = read(root / "requests" / "generate" / t / "choices.json")[s]
            require(generated == read(root / "g0.json")[t][s], "changed generation")
            stage = "g0" if generated == start[0] else "repair"
            first = record(root, stage, t, s)["implementations"][start[0]]
            require(first["candidate"] == start[1] and first["status"] == "valid", "unverified start")
            arms = histories[t][s]
            require(
                set(arms) == ({"fixed", "adaptive", "strict"} if s in FOCUS.get(t, ()) else {"adaptive"}),
                "arms",
            )
            if "strict" in arms:
                require(arms["adaptive"][0] == arms["strict"][0], "unequal first round")
            for arm, trail in arms.items():
                require(1 <= len(trail) <= (3 if s in FOCUS.get(t, ()) else 1), "budget")
                for i, step in enumerate(trail):
                    par = selected(start, trail[:i])
                    state, allowed = offered(t, s, start, trail[:i], arm, cu)
                    require(
                        step["stage"] == f"round{i + 1}"
                        and step["parent"] == par
                        and step["state"] == state,
                        "policy drift",
                    )
                    expected_phase = ("shared" if arm != "fixed" and i == 0 else arm) + f"-round{i + 1}"
                    require(step["phase"] == expected_phase, "mixed arm history")
                    pick = (
                        next(iter(allowed))
                        if arm == "fixed"
                        else read(root / "requests" / step["phase"] / t / "choices.json")[s]
                    )
                    trial = step["trial"]
                    if trial is None:
                        require(
                            pick is None and step["result"] == {"outcome": "invalid_choice"},
                            "unrecorded attempt",
                        )
                        continue
                    p, cid = trial
                    obj = store.load(cid, task_key=t, task_hash=task_contract_hash(t, SPEC))
                    require(
                        p == pick
                        and p in allowed
                        and obj.manifest["parent_id"] == par[1]
                        and obj.files == {"kernel.py": source(t, s, p).encode()},
                        "lineage",
                    )
                    require(
                        step["result"] == compare(root, step["stage"], t, s, par[0], p), "wrong promotion"
                    )


def triplet(root, stage, t, s, a, b):
    result = compare(root, stage, t, s, a, b)
    return [
        result["outcome"],
        result.get("median"),
        result.get("gate"),
        *result.get("ratios", [None] * 3),
    ]


def table(root, starts, histories, release):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "id",
            "shape",
            "comparison",
            "left",
            "right",
            "decision",
            "median",
            "threshold",
            "wall1",
            "wall2",
            "wall3",
            "left_us",
            "right_us",
            "event_ratio",
            "release",
        ]
    )
    for t, rows in starts.items():
        for s, start in rows.items():
            arms = histories[t][s]
            ref = alternatives(start, arms)
            pick = ref["adaptive"][0]
            output = release[t][s][0]

            def add(stage, label, a, b):
                values = triplet(root, stage, t, s, a, b)
                data = [record(root, stage, t, s, i)["timings"].get(a + "--" + b) for i in range(3)]
                wall = [None] * 3
                if all(d and "times" in d for d in data):
                    wall = [median(d["times"][j] for d in data) for j in (0, 1)] + [
                        median(d["event"] for d in data)
                    ]
                writer.writerow(
                    [t, s, "x".join(map(str, ROWS[t][s]["values"])), label, a, b, *values, *wall, output]
                )

            add("final", "g0_to_selection", start[0], pick)
            add("final", "torch_to_selection", "torch", pick)
            if pick != output:
                add("rollback", "torch_to_release", "torch", output)
            if "strict" in arms:
                for k in ["first", "fixed", "strict"]:
                    add("final", k + "_to_selection", ref[k][0], pick)
                    add("final", "g0_to_" + k, start[0], ref[k][0])
                add("final", "fixed_to_strict", ref["fixed"][0], ref["strict"][0])
            for arm, trail in arms.items():
                for x in trail:
                    label = x["stage"] + "_" + arm
                    if x["trial"]:
                        add(x["stage"], label, x["parent"][0], x["trial"][0])
                    else:
                        writer.writerow(
                            [
                                t,
                                s,
                                "x".join(map(str, ROWS[t][s]["values"])),
                                label,
                                x["parent"][0],
                                "",
                                "invalid_choice",
                                *[""] * 8,
                                output,
                            ]
                        )
            if not arms["adaptive"][0]["trial"]:
                a, b = read(root / "stages/diagnostic/job.json")[t][s]["pairs"][0]
                add("diagnostic", "diagnostic_only", a, b)
    return stream.getvalue().encode("utf8")


def audit(root, starts, histories, release):
    stats = audit_stages(root)
    audit_history(root, starts, histories)
    for t, rows in starts.items():
        for s, start in rows.items():
            picked = selected(start, histories[t][s]["adaptive"])
            decision = compare(root, "final", t, s, start[0], picked[0])["outcome"]
            final = picked if decision == "confirmed" else start
            require(final == release[t][s], "unconfirmed delivery")
            stage = "final" if picked == final else "rollback"
            for w in range(3):
                require(
                    record(root, stage, t, s, w)["implementations"][final[0]]["status"] == "valid",
                    "invalid release",
                )
            require(
                len(compare(root, stage, t, s, "torch", final[0])["ratios"]) == 3, "incomplete release"
            )
    data = table(root, starts, histories, release)
    stats.update(csv_sha256=sha(data), usage=costs(root))
    return data, stats


def finish(root, starts, histories):
    release = validate(root, starts, histories)
    changes = {}
    selection = read(root / "selection.json")
    for t, rows in release.items():
        for s, pick in rows.items():
            if pick != selection[t][s]:
                pair(changes, t, s, None, pick)
    run(root, "rollback", changes)
    run(root, "diagnostic", fallback_job(root, starts, histories))
    data, stats = audit(root, starts, histories, release)
    freeze(root / "release.json", release)
    for t, rows in release.items():
        for s, pick in rows.items():
            _, p, obj = dispatch(root, t, ROWS[t][s]["values"])
            require(pick == [p, obj.id], "dispatch differs")
    output = root / "results.csv"
    if output.exists():
        require(output.read_bytes() == data, "results changed")
    else:
        output.write_bytes(data)
    freeze(root / "audit.json", stats)
    print("verified", stats, flush=True)


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]).resolve()
    data, stats = audit(
        root,
        read(root / "accepted.json"),
        read(root / "round3-history.json"),
        read(root / "release.json"),
    )
    require(
        data == (root / "results.csv").read_bytes() and stats == read(root / "audit.json"),
        "replay mismatch",
    )
    print("verified", stats["csv_sha256"])
