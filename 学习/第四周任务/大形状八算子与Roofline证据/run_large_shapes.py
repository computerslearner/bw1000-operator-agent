import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/srv/shaowenjie-storage/hlk")
OUT_ROOT = ROOT / "results/engineering/week4_large_shapes"
W3_ROOT = ROOT / "results/engineering/week3_eight_ops/20261201-01"
sys.path.insert(0, str(ROOT))

from optimization.jobs import device_slot
from runner.device_pool import binding_environment, choose, scan

PCI = "0000:9e:00.0"
OPS = ["OP01", "OP02", "OP02_W3", "OP03", "OP04", "OP05", "OP06", "OP07", "OP08"]
SHAPES_BY_OP = {
    "OP01": [("L1", (1048576,)), ("L2", (4194304,)), ("L3", (16777216,))],
    "OP02": [("L1", (512, 4097)), ("L2", (1024, 8192)), ("L3", (2048, 16384))],
    "OP02_W3": [("L1", (512, 4097)), ("L2", (1024, 8192)), ("L3", (2048, 16384))],
    "OP03": [("L1", (512, 4096)), ("L2", (1024, 8192)), ("L3", (2048, 16384))],
    "OP04": [("L1", (512, 4096)), ("L2", (1024, 8192)), ("L3", (2048, 16384))],
    "OP05": [("L1", (512, 4096)), ("L2", (1024, 8192)), ("L3", (2048, 16384))],
    "OP06": [("L1", (512, 512, 512)), ("L2", (1024, 1024, 1024)), ("L3", (2048, 2048, 2048))],
    "OP07": [("L1", (256, 1024, 1024)), ("L2", (512, 2048, 2048)), ("L3", (1024, 4096, 4096))],
    "OP08": [("L1", (1024, 4096)), ("L2", (2048, 8192)), ("L3", (2048, 16384))],
}

def get_mapping():
    inv = json.loads((W3_ROOT / "inventory.json").read_bytes())["observations"]
    return [{k: r[k] for k in ("pci_bus_id", "runtime_index")} for r in inv]

def run_sub(op_key, phase, label, shapes=()):
    unit = OUT_ROOT / "runs" / op_key / label
    unit.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "results/source_optimization/.card-0000_9e_00.0.lock"
    mapping = get_mapping()
    with device_slot(lock, wait_seconds=600):
        rows = scan(mapping, samples=5, interval=0.2)
        (unit / "admission.json").write_text(json.dumps(rows, indent=2))
        selected = choose([r if r["pci_bus_id"] == PCI else {**r, "samples": []} for r in rows], min_free_bytes=8 * 2**30, max_busy=10)
        env = binding_environment(selected)
        env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, str(OUT_ROOT / "worker_large.py"), op_key, phase, str(unit), *shapes]
        if phase.startswith("profile"):
            cmd = ["hipprof", "--hip-trace", "--trace-off", "--trace-args", "-o", str(unit / "trace"), *cmd]
        t0 = time.time()
        with (unit / "command.log").open("w") as f:
            proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=600)
        (unit / "command.json").write_text(json.dumps({"start": t0, "end": time.time(), "rc": proc.returncode, "cmd": cmd, "pci": PCI}, indent=2))
        if proc.returncode != 0:
            raise RuntimeError(f"Failed {op_key} {label}: rc={proc.returncode}, see {unit / 'command.log'}")
    print(f"DONE {op_key} {label} ({time.time() - t0:.1f}s)", flush=True)

def parse_hipprof_kernel(trace_dir: Path):
    cands = sorted(trace_dir.rglob("*kernel*.csv")) + sorted(trace_dir.rglob("*.csv"))
    seen = set()
    for p in cands:
        if p in seen: continue
        seen.add(p)
        text = p.read_text(errors="ignore").splitlines()
        if len(text) < 2: continue
        hdr = text[0]
        if not (("DurationNs" in hdr or ("BeginNs" in hdr and "EndNs" in hdr) or ("StartNs" in hdr and "EndNs" in hdr)) and ("KernelName" in hdr or "Name" in hdr)):
            continue
        by_name = {}
        total_events = 0
        for row in csv.DictReader(text):
            try:
                if "DurationNs" in row and row["DurationNs"]:
                    ns = float(row["DurationNs"])
                elif "EndNs" in row and "BeginNs" in row:
                    ns = float(row["EndNs"]) - float(row["BeginNs"])
                elif "EndNs" in row and "StartNs" in row:
                    ns = float(row["EndNs"]) - float(row["StartNs"])
                else:
                    continue
            except Exception:
                continue
            nm = (row.get("KernelName") or row.get("Name") or "unknown").strip()
            total_events += 1
            by_name.setdefault(nm, []).append(ns / 1000.0)
        if by_name:
            per_kern = {k: {"count": len(v), "median_us": round(statistics.median(v), 4)} for k, v in by_name.items()}
            min_cnt = min(len(v) for v in by_name.values())
            per_call_sum = sum(statistics.median(v) * (len(v) / min_cnt) for v in by_name.values())
            return {"file": p.name, "total_events": total_events, "per_call_kernel_us": per_call_sum, "kernels": per_kern}
    return None

def flops_and_bytes(op_key, dims):
    if op_key == "OP01":
        n = dims[0]; return 2 * n, 12 * n
    if op_key in ("OP02", "OP02_W3"):
        m, n = dims; return m * (n - 1), 4 * (m * n + m)
    if op_key == "OP03":
        m, n = dims; return 5 * m * n, 8 * m * n
    if op_key == "OP04":
        m, n = dims; return 4 * m * n, 4 * (2 * m * n + n)
    if op_key == "OP05":
        m, n = dims; return 7 * m * n, 4 * (2 * m * n + 2 * n)
    if op_key == "OP06":
        m, k, n = dims; return 2 * m * k * n, 4 * (m * k + k * n + m * n)
    if op_key == "OP07":
        m, k, n = dims; return 2 * m * k * n + 5 * m * n, 2 * (m * k + k * n + n + m * n)
    if op_key == "OP08":
        m, n = dims; return 5 * m * n, 2 * (3 * m * n + n)
    raise ValueError(op_key)

def classify(spd, g):
    if spd >= 1.0 + g: return "gain"
    if spd <= 1.0 / (1.0 + g): return "loss"
    return "tie"

def main():
    os.sched_setaffinity(0, {100, 101, 102, 103})
    summary_rows = []
    for op_key in OPS:
        sids = [s for s, _ in SHAPES_BY_OP[op_key]]
        op_dir = OUT_ROOT / "runs" / op_key
        if not (op_dir / "gate/checks.json").exists():
            run_sub(op_key, "gate", "gate", sids)
        if not (op_dir / "aa/L3.json").exists():
            run_sub(op_key, "aa", "aa", sids)
        for ph in ("screen", "confirm1", "confirm2"):
            if not (op_dir / ph / "L3.json").exists():
                run_sub(op_key, ph, ph, sids)
        # hipprof on all 3 shapes for both mode=0 and mode=1 (fast, ~1-2s each)
        for sid in sids:
            for md in (0, 1):
                lbl = f"profile_{sid}_m{md}"
                if not (op_dir / lbl / "command.json").exists():
                    run_sub(op_key, f"profile{md}", lbl, [sid])

        # Aggregate
        for sid, dims in SHAPES_BY_OP[op_key]:
            aa = json.loads((op_dir / "aa" / f"{sid}.json").read_text())
            s_aa = aa["wall_speedup"]
            d = max(s_aa, 1.0 / s_aa) - 1.0
            def _rel_iqr(side):
                xs = side["wall_group_mean_us"]["samples_us"]
                q = statistics.quantiles(xs, n=4, method="inclusive")
                return (q[2] - q[0]) / statistics.median(xs)
            def _p90(side):
                xs = sorted(side["wall_group_mean_us"]["samples_us"])
                return xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]
            iqr_aa = max(_rel_iqr(aa["reference"]), _rel_iqr(aa["candidate"]))
            g = max(0.03, 3.0 * d)
            wins = [json.loads((op_dir / ph / f"{sid}.json").read_text()) for ph in ("screen", "confirm1", "confirm2")]
            spds = [w["wall_speedup"] for w in wins]
            cats = [classify(s, g) for s in spds]
            final_cat = cats[0] if len(set(cats)) == 1 else "mixed"
            ref_wall = statistics.median([w["reference"]["wall_group_mean_us"]["median_us"] for w in wins])
            cand_wall = statistics.median([w["candidate"]["wall_group_mean_us"]["median_us"] for w in wins])
            ref_p90 = statistics.median([_p90(w["reference"]) for w in wins])
            cand_p90 = statistics.median([_p90(w["candidate"]) for w in wins])

            p0 = parse_hipprof_kernel(op_dir / f"profile_{sid}_m0")
            p1 = parse_hipprof_kernel(op_dir / f"profile_{sid}_m1")
            k0 = p0["per_call_kernel_us"] if p0 else None
            k1 = p1["per_call_kernel_us"] if p1 else None
            flops, mbytes = flops_and_bytes(op_key, dims)
            ai = flops / mbytes
            row = {
                "op": op_key, "shape": sid, "dims": "x".join(map(str, dims)),
                "aa_noise_d": round(d, 5), "aa_iqr": round(iqr_aa, 5), "g": round(g, 5),
                "screen_spd": round(spds[0], 5), "confirm1_spd": round(spds[1], 5), "confirm2_spd": round(spds[2], 5),
                "median_spd": round(statistics.median(spds), 5),
                "decision": final_cat, "categories": "|".join(cats),
                "ref_wall_us": round(ref_wall, 3), "cand_wall_us": round(cand_wall, 3),
                "ref_p90_us": round(ref_p90, 3), "cand_p90_us": round(cand_p90, 3),
                "ref_kernel_us": round(k0, 3) if k0 else None,
                "cand_kernel_us": round(k1, 3) if k1 else None,
                "kernel_spd": round(k0 / k1, 5) if (k0 and k1) else None,
                "flops": flops, "min_bytes": mbytes, "ai_flop_per_byte": round(ai, 4),
                "ref_kernel_gflops": round((flops / (k0 * 1e-6)) / 1e9, 2) if k0 else None,
                "cand_kernel_gflops": round((flops / (k1 * 1e-6)) / 1e9, 2) if k1 else None,
                "ref_kernel_gbs": round((mbytes / (k0 * 1e-6)) / 1e9, 2) if k0 else None,
                "cand_kernel_gbs": round((mbytes / (k1 * 1e-6)) / 1e9, 2) if k1 else None,
                "cand_wall_gflops": round((flops / (cand_wall * 1e-6)) / 1e9, 2),
                "cand_wall_gbs": round((mbytes / (cand_wall * 1e-6)) / 1e9, 2),
                "profile0_kernels": p0["kernels"] if p0 else None,
                "profile1_kernels": p1["kernels"] if p1 else None,
            }
            summary_rows.append(row)

    (OUT_ROOT / "large_shapes_summary.json").write_text(json.dumps(summary_rows, indent=2))
    csv_cols = [k for k in summary_rows[0].keys() if not k.endswith("_kernels")]
    with (OUT_ROOT / "large_shapes_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r[k] for k in csv_cols})
    print("ALL_LARGE_SHAPES_DONE", len(summary_rows), flush=True)

if __name__ == "__main__":
    main()
