"""Offline audit and compact results for the paired-agent-01 development study."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    cards, pids, failures, graphs, budgets = set(), set(), [], {}, {}
    checks = 0
    for p in sorted(root.glob("*/w?/runtime.json")):
        d = p.parent
        runtime, pool = read(p), read(d / "device.json")
        dispatch = read(d / "device.dispatch.json")
        selected = pool["selected"]
        assert pool["status"] == "selected" and dispatch["returncode"] == 0
        assert len(pool["observations"]) == 8
        assert all(len(row["samples"]) == 5 for row in pool["observations"])
        assert all(
            s["gpu_busy_percent"] <= 5 and s["vram_total_bytes"] - s["vram_used_bytes"] >= 48 * 2**30
            for s in selected["samples"]
        )
        assert runtime["device"]["pci_bus_id"].lower() == selected["pci_bus_id"]
        cards.add(selected["pci_bus_id"])
        assert runtime["pid"] not in pids and (d / "done.json").exists()
        pids.add(runtime["pid"])
        for hip in d.rglob("*.hip"):
            data = read(hip.with_suffix(".json"))
            assert data["passed"] and data["hip"] == sha(hip)
            assert data["source"] == sha(hip.with_suffix(".py"))
            assert all(x["status"] == "provisional_pass" for x in data["checks"])
            checks += len(data["checks"])
            signature = hip.stem, tuple(data["shape"])
            evidence = data["hip"], [x["inputs"] for x in data["checks"]]
            assert graphs.setdefault(signature, evidence) == evidence
        for f in d.glob("*.failure.json"):
            assert "too many values to unpack (expected 2)" in read(f)["error"]
            failures.append(f.relative_to(root).as_posix())
    assert len(cards) == 1 and len(pids) == 30
    assert all(p in [f"confirm/w{i}/mmac_128_128_32.failure.json" for i in range(3)] for p in failures)
    for job in root.glob("*/job.json"):
        for a, b in read(job)["pairs"]:
            if failures and (job.parent.name, a, b) == ("confirm", "torch", "mmac_128_128_32"):
                assert read(root / "reviewed.json")["mm-41-dual-vs-torch"]["supplement"] == "reference"
                continue
            compare(root, job.parent.name, a, b)
    for r in root.glob("requests/*/request-state.json"):
        folder = r.parent
        state = read(r)
        assert state["status"] == "parsed"
        for kind in ("request", "response"):
            assert sha(folder / (kind + ".json")) == state[kind + "_sha256"]
        decision = read(folder / "decision.json")
        sent = read(folder / "request.json")
        payload = json.loads(sent["messages"][1]["content"])
        assert decision == json.loads(read(folder / "response.json")["choices"][0]["message"]["content"])
        assert decision["choice"] in payload["menu"] and sent["max_tokens"] == 384
        if "-blind-" in folder.name:
            assert all(set(x) == {"tried"} for x in payload["history"])
        budgets[folder.name] = (decision["choice"], state["usage"]["total_tokens"])
    assert len(budgets) == 49
    print(
        "PCI",
        cards,
        "processes",
        len(pids),
        "checks",
        checks,
        "routing errors",
        len(failures),
        "requests",
        len(budgets),
        "tokens",
        sum(t for _, t in budgets.values()),
    )
    return budgets


def compare(root, job, a, b):
    if a == b:
        return ["same", 1.0, 1.0, 1.0]
    path = root / job
    key = a + "--" + b
    ratios, noise = [], []
    for window, suffix in [(0, ".aa0"), (0, ".aa1"), (0, ""), (1, ""), (2, "")]:
        data = read(path / f"w{window}" / (key + suffix + ".json"))
        medians = []
        for side in ("reference", "candidate"):
            values = [
                s["elapsed_us"]
                for s in data["samples"]
                if s["implementation"] == side and s["metric"] == "wall_group_mean_us"
            ]
            assert len(values) == 15
            lo, mid, hi = statistics.quantiles(values, method="inclusive")
            noise.append((hi - lo) / mid)
            medians.append(mid)
        ratio = medians[0] / medians[1]
        assert abs(ratio - data["wall_speedup"]) < 1e-10
        ratios.append(ratio)
    drift = max(max(v, 1 / v) - 1 for v in ratios[:2])
    gate = 1 + max(0.03, 3 * drift)
    ab = ratios[2:]
    labels = {"confirmed" if s >= gate else "loss" if s <= 1 / gate else "flat" for s in ab}
    verdict = labels.pop() if len(labels) == 1 and max(noise + [drift]) <= 0.10 else "unstable"
    return [verdict] + [round(s, 6) for s in ab]


def rows(root, budgets):
    search = read(root / "step4-state.json")
    mm, rescue = read(root / "tournament.json"), read(root / "reopen.json")
    for name, x in read(root / "reviewed.json").items():
        outcome = compare(root, x.get("supplement", "confirm"), x["base"], x["final"])
        assert outcome[0] == x["outcome"], name
    for label, s in list(search["ln"].items()) + list(rescue.items()):
        parent = "reload_128"
        for r in s["lineage"]["rounds"]:
            assert r["parent_id"] == parent
            result = compare(root, r["evidence"]["job"], parent, r["child_id"])
            assert result[0] == r["outcome"] and r["promoted"] == (result[0] == "confirmed")
            if r["promoted"]:
                parent = r["child_id"]
        assert parent == s["best"], label
    for key, x in mm.items():
        for event in x["events"]:
            assert compare(root, "selection", event["base"], event["child"])[0] == event["outcome"]
        if key.endswith("dual"):
            c = x["group"]["candidates"]
            assert len({e["family"] for e in c}) == 2 and all(e["stable_speedups"]["D08"] > 0 for e in c)
            assert max(c, key=lambda e: e["stable_speedups"]["D08"])["candidate_id"] == x["best"]
    for seed in ("41", "89", "137"):
        for task, arm_names, base in [
            ("ln", ("fixed", "blind", "feedback", "inherit", "reopen"), "reload_128"),
            ("mm", ("fixed", "single", "dual"), "scalar_128"),
        ]:
            for arm in arm_names:
                key = f"{task}-{seed}-{arm}"
                job = "confirm"
                if task == "ln":
                    s = rescue[seed] if arm == "reopen" else search["ln"][key]
                    trial = [r["child_id"] for r in s["lineage"]["rounds"]]
                    best = s["best"]
                    reused = arm == "reopen" and s["lineage"]["rounds"][0]["promoted"]
                    if arm == "reopen" and not reused:
                        job = "recheck"
                    names = [f"ln-{seed}-shared-1"] + [
                        f"ln-{seed}-{'inherit' if reused else arm}-{t}" for t in (2, 3)
                    ]
                else:
                    best, trial = mm[key]["best"], search["mm"][key]
                    names = [f"{key}-{t}" for t in range(1, 5)]
                if arm == "fixed":
                    names = []
                else:
                    assert [budgets[n][0] for n in names] == trial
                yield [
                    task,
                    seed,
                    arm,
                    " > ".join(trial),
                    best,
                    len(names),
                    sum(budgets[n][1] for n in names),
                    job,
                    base,
                    *compare(root, job, base, best),
                ]
    for job, a, b in [
        ("recheck", "reload_128", "cache_128"),
        ("recheck", "reload_128", "parallel_128"),
        ("recheck", "parallel_128", "both_128"),
        ("confirm", "both_256", "both_128"),
        ("confirm", "mmac_128_128_64", "mmac_128_128_32"),
        ("reference", "torch", "mmac_128_128_32"),
        ("confirm", "torch", "both_128"),
    ]:
        yield [
            "mm" if b.startswith("mmac") else "ln",
            "",
            "contrast",
            "",
            b,
            "",
            "",
            job,
            a,
            *compare(root, job, a, b),
        ]


def main(root, output):
    if not __debug__:
        raise RuntimeError("audit requires assertions enabled")
    data = list(rows(root, verify(root)))
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "task seed arm search_order final charged_requests charged_tokens job reference verdict wall1 wall2 wall3".split()
        )
        writer.writerows(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
