import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/srv/shaowenjie-storage/hlk")
OUT_ROOT = ROOT / "results/engineering/week4_mmac_matmul"
W3_ROOT = ROOT / "results/engineering/week3_eight_ops/20261201-01"
sys.path.insert(0, str(ROOT))

from optimization.jobs import device_slot
from runner.device_pool import binding_environment, choose, scan

PCI = "0000:9e:00.0"
SHAPES = {
    "M1": (128, 128, 128),
    "M2": (512, 512, 512),
    "M3": (1024, 1024, 1024),
    "M4": (2048, 2048, 2048),
    "M5": (512, 4096, 4096),
    "M6": (1000, 1024, 1000),
    "M_PEAK": (4096, 4096, 4096),
}
STUDY_SHAPES = ["M1", "M2", "M3", "M4", "M5", "M6"]
ALL_SHAPES = STUDY_SHAPES + ["M_PEAK"]

def get_mapping():
    inv = json.loads((W3_ROOT / "inventory.json").read_bytes())["observations"]
    return [{k: r[k] for k in ("pci_bus_id", "runtime_index")} for r in inv]

def run_sub(label, phase, extra_args=(), profile=False):
    unit = OUT_ROOT / "runs" / label
    unit.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "results/source_optimization/.card-0000_9e_00.0.lock"
    mapping = get_mapping()
    with device_slot(lock, wait_seconds=600):
        rows = scan(mapping, samples=5, interval=0.2)
        (unit / "admission.json").write_text(json.dumps(rows, indent=2))
        selected = choose([r if r["pci_bus_id"] == PCI else {**r, "samples": []} for r in rows], min_free_bytes=8 * 2**30, max_busy=10)
        env = binding_environment(selected)
        env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, str(OUT_ROOT / "worker_mmac.py"), phase, str(unit), *extra_args]
        if profile:
            cmd = ["hipprof", "--hip-trace", "--trace-off", "--trace-args", "-o", str(unit / "trace"), *cmd]
        t0 = time.time()
        with (unit / "command.log").open("w") as f:
            proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=600)
        (unit / "command.json").write_text(json.dumps({"start": t0, "end": time.time(), "rc": proc.returncode, "cmd": cmd, "pci": PCI}, indent=2))
        if proc.returncode != 0:
            raise RuntimeError(f"Failed {label}: rc={proc.returncode}, see {unit / 'command.log'}")
    print(f"DONE {label} ({time.time() - t0:.1f}s)", flush=True)

def parse_trace_kernel_csv(trace_dir: Path):
    p = trace_dir / "trace.kernel.csv"
    if not p.exists():
        return None
    kernels = {}
    base_calls = None
    with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        for r in csv.DictReader(f):
            nm = (r.get("Name") or "").strip()
            if not nm or nm == "Total":
                continue
            calls = int(float(r["Calls"]))
            avg_us = float(r["AverageNs"]) / 1000.0
            if base_calls is None or calls < base_calls:
                base_calls = calls
            kernels[nm] = {"calls": calls, "avg_us": round(avg_us, 4), "pars": r.get("Pars", "")}
    if not kernels or not base_calls:
        return None
    per_call = sum(v["avg_us"] * (v["calls"] / base_calls) for v in kernels.values())
    return {"per_call_us": per_call, "kernels": kernels}

def main():
    os.sched_setaffinity(0, {100, 101, 102, 103})
    if not (OUT_ROOT / "runs/isa/isa_verification.json").exists():
        run_sub("isa", "isa")
    if not (OUT_ROOT / "runs/gate/checks.json").exists():
        run_sub("gate", "gate", ALL_SHAPES)

    # A/A calibration on mmac_64x64x32
    if not (OUT_ROOT / "runs/aa_mmac64/M_PEAK.json").exists():
        run_sub("aa_mmac64", "pair", ["mmac_64x64x32", "mmac_64x64x32", *ALL_SHAPES])

    # 3-window paired comparisons:
    # P1: scalar_tiled_fp16 vs mmac_64x64x32 (M1..M6)
    # P2: mmac_64x64x32 vs mmac_128x128x32_swz (M1..M6, M_PEAK)
    # P3: mmac_128x128x32_swz vs torch_mm_fp16 (M1..M6, M_PEAK)
    pairs = [
        ("p1_scalar_vs_mmac64", "scalar_tiled_fp16", "mmac_64x64x32", STUDY_SHAPES),
        ("p2_mmac64_vs_mmac128", "mmac_64x64x32", "mmac_128x128x32_swz", ALL_SHAPES),
        ("p3_mmac128_vs_torch", "mmac_128x128x32_swz", "torch_mm_fp16", ALL_SHAPES),
    ]
    for pname, va, vb, sids in pairs:
        for ph in ("screen", "confirm1", "confirm2"):
            lbl = f"{pname}_{ph}"
            if not (OUT_ROOT / "runs" / lbl / f"{sids[-1]}.json").exists():
                run_sub(lbl, "pair", [va, vb, *sids])

    # Independent hipprof for all variants on all shapes
    for sid in ALL_SHAPES:
        variants = ["mmac_64x64x32", "mmac_128x128x32_swz", "torch_mm_fp16"] if sid == "M_PEAK" else ["scalar_tiled_fp16", "mmac_64x64x32", "mmac_128x128x32_swz", "torch_mm_fp16"]
        for var in variants:
            lbl = f"prof_{sid}_{var}"
            if not (OUT_ROOT / "runs" / lbl / "command.json").exists():
                run_sub(lbl, "profile", [sid, var], profile=True)

    # Aggregate summary
    rows = []
    for sid in ALL_SHAPES:
        m, k, n = SHAPES[sid]
        flops = 2 * m * k * n
        mbytes = 2 * (m * k + k * n + m * n)
        ai = flops / mbytes

        aa = json.loads((OUT_ROOT / "runs/aa_mmac64" / f"{sid}.json").read_text())
        s_aa = aa["wall_speedup"]
        d_aa = max(s_aa, 1.0 / s_aa) - 1.0
        g = max(0.03, 3.0 * d_aa)

        def load_pair(pname):
            ws = [json.loads((OUT_ROOT / "runs" / f"{pname}_{ph}" / f"{sid}.json").read_text()) for ph in ("screen", "confirm1", "confirm2")]
            a_med = statistics.median([w["reference"]["wall_group_mean_us"]["median_us"] for w in ws])
            b_med = statistics.median([w["candidate"]["wall_group_mean_us"]["median_us"] for w in ws])
            spds = [w["wall_speedup"] for w in ws]
            return a_med, b_med, statistics.median(spds), spds

        scalar_w = mmac64_w = mmac128_w = torch_w = None
        spd_s_m64 = spd_m64_m128 = spd_m128_torch = None
        if sid != "M_PEAK":
            scalar_w, mmac64_w_p1, spd_s_m64, _ = load_pair("p1_scalar_vs_mmac64")
        mmac64_w, mmac128_w_p2, spd_m64_m128, _ = load_pair("p2_mmac64_vs_mmac128")
        mmac128_w, torch_w, spd_m128_torch, _ = load_pair("p3_mmac128_vs_torch")

        def prof_us(var):
            d = OUT_ROOT / "runs" / f"prof_{sid}_{var}"
            p = parse_trace_kernel_csv(d) if d.exists() else None
            return round(p["per_call_us"], 3) if p else None

        k_scalar = prof_us("scalar_tiled_fp16") if sid != "M_PEAK" else None
        k_m64 = prof_us("mmac_64x64x32")
        k_m128 = prof_us("mmac_128x128x32_swz")
        k_torch = prof_us("torch_mm_fp16")

        def tflops(us):
            return round((flops / (us * 1e-6)) / 1e12, 3) if us else None

        best_mmac_w = min(mmac64_w, mmac128_w)
        best_mmac_k = min(k_m64, k_m128) if (k_m64 and k_m128) else (k_m128 or k_m64)

        rows.append({
            "shape": sid, "dims": f"{m}x{k}x{n}", "flops_g": round(flops / 1e9, 4), "ai_flop_per_byte": round(ai, 2),
            "aa_d": round(d_aa, 5), "g": round(g, 5),
            "scalar_wall_us": round(scalar_w, 3) if scalar_w else None,
            "mmac64_wall_us": round(mmac64_w, 3),
            "mmac128_wall_us": round(mmac128_w, 3),
            "torch_wall_us": round(torch_w, 3),
            "spd_mmac64_vs_scalar": round(spd_s_m64, 3) if spd_s_m64 else None,
            "spd_mmac128_vs_mmac64": round(spd_m64_m128, 3),
            "spd_best_mmac_vs_scalar": round(scalar_w / best_mmac_w, 3) if scalar_w else None,
            "pct_of_torch_wall": round((torch_w / best_mmac_w) * 100.0, 2),
            "scalar_kern_us": k_scalar, "mmac64_kern_us": k_m64, "mmac128_kern_us": k_m128, "torch_kern_us": k_torch,
            "scalar_tflops_kern": tflops(k_scalar), "mmac64_tflops_kern": tflops(k_m64),
            "mmac128_tflops_kern": tflops(k_m128), "torch_tflops_kern": tflops(k_torch),
            "mmac64_tflops_wall": tflops(mmac64_w), "mmac128_tflops_wall": tflops(mmac128_w), "torch_tflops_wall": tflops(torch_w),
        })

    (OUT_ROOT / "mmac_summary.json").write_text(json.dumps(rows, indent=2))
    with (OUT_ROOT / "mmac_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("ALL_MMAC_DONE", len(rows), flush=True)

if __name__ == "__main__":
    main()
