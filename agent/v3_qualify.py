"""Quarantine unsafe arithmetic, retest affected schedules and require expanded acceptance."""

import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path

from agent.v3_model import freeze, read
from analysis.v3_compact import replay
from analysis.v3_results import audit_stages, require
from optimization.v3_measure import compare, pair, register, run
from optimization.v3_space import PANEL, ROWS, sha
from runner.contract import ROOT
from scripts.v3_compact_rule import winner


def conservative(p, *, reduction_width=None):
    if p.startswith("grouped_") and reduction_width is not None and reduction_width > 4096:
        # Reuse the existing streamed challenger as the corrected base, never as a speed win.
        return "tiled_64_256"
    return p.replace("halfmm_", "mmac_", 1) if p.startswith("halfmm_") else p


def qualify(parent, root):
    if parent == root or PANEL != "transfer" or not __debug__:
        raise ValueError("separate transfer evidence directory required")
    require(read(parent / "mode.json")["mode"] == "guarded", "expected guarded proposals")
    replay(parent)
    for file in ("hardware.json", "contract.json"):
        freeze(root / file, read(parent / file))
    freeze(
        root / "qualification.json",
        dict(
            policy="exclude halfmm and grouped long reductions on both sides; no extra search",
            parent=sha((parent / "audit.json").read_bytes()),
            intent=sha((parent / "intents.json").read_bytes()),
            implementation=sha(Path(__file__).read_bytes()),
            test=sha((ROOT / "tests/v3_device_acceptance.py").read_bytes()),
        ),
    )
    plans = read(parent / "intents.json")
    retry = {}
    mapped = {}
    for t, rows in plans.items():
        for s, item in rows.items():
            g0 = item["g0"][0]
            proposal = item["strong"][0] if item["strong"] else g0
            width = ROWS[t][s]["values"][-1] if t == "reduce_sum_v1" else None
            a, b = (conservative(p, reduction_width=width) for p in (g0, proposal))
            base = [a, register(root, t, s, a)]
            trial = [b, register(root, t, s, b, base[1])] if a != b else base
            affected = (a, b) != (g0, proposal)
            if affected and a != b:
                pair(retry, t, s, base, trial)
            mapped[t, s] = base, trial, affected
    run(root, "precision", retry)
    job = {}
    picks = {}
    for (t, s), (base, trial, affected) in mapped.items():
        pick = winner(
            root if affected else parent, "precision" if affected else "search", t, s, base, trial
        )
        picks[t, s] = pick
        pair(job, t, s, None, base)
        pair(job, t, s, base, pick)
        pair(job, t, s, None, pick)
    run(root, "confirm", job)
    pending = {}
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        [
            "task",
            "id",
            "shape",
            "precision_changed",
            "base",
            "attempt",
            "search",
            "confirmed",
            "release",
            "gain",
            "wall1",
            "wall2",
            "wall3",
            "torch_decision",
            "torch_ratio",
            "torch1",
            "torch2",
            "torch3",
        ]
    )
    for (t, s), (base, trial, affected) in mapped.items():
        pick = picks[t, s]
        first = compare(
            root if affected else parent, "precision" if affected else "search", t, s, base[0], trial[0]
        )
        result = compare(root, "confirm", t, s, base[0], pick[0])
        keep = winner(root, "confirm", t, s, base, pick)
        pending.setdefault(t, {})[s] = keep
        ref = compare(root, "confirm", t, s, "torch", keep[0])
        require(len(ref.get("ratios", [])) == 3, "missing valid reference")
        gain = compare(root, "confirm", t, s, base[0], keep[0])
        out.writerow(
            [
                t,
                s,
                "x".join(map(str, ROWS[t][s]["values"])),
                affected,
                base[0],
                trial[0],
                first["outcome"],
                result["outcome"],
                keep[0],
                gain["median"],
                *result.get("ratios", [""] * 3),
                ref["outcome"],
                ref["median"],
                *ref["ratios"],
            ]
        )
    stats = audit_stages(root)
    freeze(root / "pending.json", pending)
    stamp = root / "acceptance.json"
    device = root / "api-device.json"
    pci = read(root / "hardware.json")["device"]["pci_bus_id"]
    if not stamp.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "runner.device_pool",
                "--pci",
                pci,
                "--record",
                str(device),
                "--max-busy",
                "5",
                "--min-free-gib",
                "40",
                "--",
                sys.executable,
                str(ROOT / "tests/v3_device_acceptance.py"),
                str(root),
                str(stamp),
                "pending",
                "--extended",
            ],
            check=True,
            timeout=1800,
        )
    checks = read(stamp)
    require(
        read(root / "api-device.dispatch.json")["returncode"] == 0
        and not checks["failures"]
        and checks["device"]["pci_bus_id"] == pci
        and checks["version"] == "pending",
        "failed acceptance",
    )
    for t, rows in ROWS.items():
        for s in rows:
            cases = checks["checks"][t][s]
            require(
                set(cases) == {str(n) for n in range(2026, 2036)}
                and all(c["status"] == "provisional_pass" for c in cases.values()),
                "missing acceptance cases",
            )
    data = stream.getvalue().encode()
    path = root / "results.csv"
    if path.exists():
        require(path.read_bytes() == data, "changed qualification output")
    else:
        path.write_bytes(data)
    freeze(root / "audit.json", dict(**stats, csv=sha(data), acceptance=sha(stamp.read_bytes())))
    freeze(root / "release.json", pending)
    print("published", sha(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    qualify(args.parent.resolve(), args.root.resolve())
