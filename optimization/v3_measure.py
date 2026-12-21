"""Frozen source identity, process placement and replayable A/A and A/B decisions."""

import difflib
import statistics
import subprocess
import sys
from pathlib import Path

from agent.v3_model import freeze, read
from optimization.candidates import (
    CandidateStore,
    encode_unified_diff,
    task_contract_hash,
)
from optimization.v3_space import SPEC, identity, options, sha, source


def register(root, task, sid, plan, parent=None):
    store = CandidateStore(root / "candidates")
    body = source(task, sid, plan)
    if parent:
        old = store.load(parent, task_key=task, task_hash=task_contract_hash(task, SPEC))
        lines = old.files["kernel.py"].decode().splitlines(True)
        patch = encode_unified_diff(
            difflib.unified_diff(lines, body.splitlines(True), "a/kernel.py", "b/kernel.py")
        )
        candidate = store.apply(task, parent, patch, shape_spec=SPEC)
    else:
        folder = root / "generated" / task / sid / plan
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "kernel.py"
        if path.exists() and path.read_text() != body:
            raise ValueError("changed source")
        if not path.exists():
            path.write_text(body)
        candidate = store.register(task, folder, "kernel.py", shape_spec=SPEC)
    assert candidate.files["kernel.py"] == body.encode()
    return candidate.id


def pair(job, task, sid, a, b):
    """The value of each arm is (plan, registered id). None denotes the task reference."""
    item = job.setdefault(task, {}).setdefault(sid, {"candidates": {}, "pairs": []})
    for p, cid in (x for x in (a, b) if x):
        item["candidates"].setdefault(p, cid)
    key = [a[0] if a else "torch", b[0]]
    if key[0] != key[1] and key not in item["pairs"]:
        item["pairs"].append(key)


def run(root, name, job, windows=3):
    if not job:
        return
    contract = read(root / "contract.json")
    if (
        contract["inputs"] != identity()
        or sha((root / "hardware.json").read_bytes()) != contract["hardware"]
    ):
        raise ValueError("changed task, generator inputs or hardware")
    pci = read(root / "hardware.json")["device"]["pci_bus_id"].lower()
    base = root / "stages" / name
    freeze(base / "job.json", job)
    for w in range(windows):
        folder = base / f"w{w}"
        if (folder / "done.json").exists():
            meta = read(folder / "done.json")
            if (
                meta["pci"].lower() != pci
                or meta["job"] != sha((base / "job.json").read_bytes())
                or read(folder / "device.dispatch.json")["returncode"] != 0
            ):
                raise ValueError("inconsistent completed worker")
            continue
        if folder.exists():
            raise RuntimeError(f"incomplete worker: inspect and retain {folder} before resuming")
        folder.mkdir()
        command = [
            sys.executable,
            "-m",
            "runner.device_pool",
            "--pci",
            pci,
            "--record",
            str(folder / "device.json"),
            "--max-busy",
            "5",
            "--min-free-gib",
            "40",
            "--",
            sys.executable,
            "-m",
            "runner.v3_worker",
            str(folder),
        ]
        subprocess.run(command, check=True, timeout=3600)


def initial(root):
    job = {}
    for task, shapes in read(root / "g0.json").items():
        for sid, plan in shapes.items():
            if plan:
                pair(job, task, sid, None, [plan, register(root, task, sid, plan)])
    run(root, "g0", job, 1)
    accepted, repair = {}, {}
    for task, shapes in read(root / "g0.json").items():
        accepted[task] = {}
        for sid, plan in shapes.items():
            if plan and valid(root, "g0", task, sid, plan):
                accepted[task][sid] = [plan, job[task][sid]["candidates"][plan]]
                continue
            safe = next(p for p in options(task, sid) if p != plan)
            pair(repair, task, sid, None, [safe, register(root, task, sid, safe)])
    run(root, "repair", repair, 1)
    for task, shapes in repair.items():
        for sid, item in shapes.items():
            plan, cid = next(iter(item["candidates"].items()))
            if valid(root, "repair", task, sid, plan):
                accepted[task][sid] = [plan, cid]
    return freeze(root / "accepted.json", accepted)


def record(root, stage, task, sid, w=0):
    return read(root / "stages" / stage / f"w{w}" / task / sid / "result.json")


def valid(root, stage, task, sid, plan):
    return record(root, stage, task, sid)["implementations"][plan]["status"] == "valid"


def classify(aa, ab, noise):
    drift = max(max(v, 1 / v) - 1 for v in aa)
    gate = 1 + max(0.03, 3 * drift)
    outcomes = {"confirmed" if v >= gate else "loss" if v <= 1 / gate else "flat" for v in ab}
    label = outcomes.pop() if max(drift, noise) <= 0.1 and len(outcomes) == 1 else "unstable"
    return dict(outcome=label, aa=aa, gate=gate, iqr=noise, ratios=ab, median=statistics.median(ab))


def compare(root, stage, task, sid, a, b):
    if a == b:
        return dict(outcome="same", median=1.0)
    base = root / "stages" / stage
    noise, ratios, inputs = [], [], None
    signatures = {}
    for w, key in [(0, a + "-aa0"), (0, a + "-aa1")] + [(i, a + "--" + b) for i in range(3)]:
        item = record(root, stage, task, sid, w)
        if inputs is not None and inputs != item["inputs"]:
            raise ValueError("changed inputs")
        inputs = item["inputs"]
        for plan in (a, b):
            if plan == "torch":
                continue
            candidate = item["implementations"][plan]
            if candidate["status"] != "valid":
                return dict(outcome=candidate["status"], failed=plan)
            sig = candidate["hip"], candidate["source"]
            if signatures.setdefault(plan, sig) != sig:
                return dict(outcome="changed_code")
        if item["timings"].get(a + "--" + b, {}).get("same_hip"):
            return dict(outcome="same_hip", median=1.0)
        path = base / f"w{w}" / task / sid / (key + ".json")
        if sha(path.read_bytes()) != item["timings"][key]["digest"]:
            raise ValueError("raw samples changed")
        raw = read(path)
        times = []
        for side in ("reference", "candidate"):
            values = [
                s["elapsed_us"]
                for s in raw["samples"]
                if s["implementation"] == side and s["metric"] == "wall_group_mean_us"
            ]
            if len(values) != 15 or not all(0 < value < float("inf") for value in values):
                raise ValueError("incomplete or invalid timing samples")
            q, m, r = statistics.quantiles(values, method="inclusive")
            noise.append((r - q) / m)
            times.append(m)
        ratios.append(times[0] / times[1])
    return classify(ratios[:2], ratios[2:], max(noise))


if __name__ == "__main__":
    initial(Path(sys.argv[1]).resolve())
