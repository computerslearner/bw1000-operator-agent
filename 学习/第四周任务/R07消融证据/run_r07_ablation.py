"""Controlled single-factor ablation for Week 3 R07 (4x16384) 2.44x regression on HCU7."""
import argparse, csv, ctypes, json, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path

from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device_pool import binding_environment, choose, scan
from runner.observation import digest

OUT = ROOT / "results/engineering/week4_r07_ablation"
PCI = "0000:9e:00.0"
CPU = [100, 101, 102, 103]

VARIANTS = [
    (0, "v0_parent_buf_x2_acc2_r64", "Parent R07: 64 rounds, hcu_buffer_load<float,2>, 2 accumulators"),
    (1, "v1_buf_x2_acc1_r64", "Isolate Acc: 64 rounds, hcu_buffer_load<float,2>, 1 accumulator"),
    (2, "v2_buf_x1_acc2_r64", "Isolate Width: 64 rounds, 2x hcu_buffer_load<float,1>, 2 accumulators"),
    (3, "v3_ptr_x1_acc2_r64", "Isolate Intrinsic(64r): 64 rounds, 2x plain ptr X[...], 2 accumulators"),
    (4, "v4_buf_x1_acc1_r128", "Isolate Rounds+Intrinsic: 128 rounds, 1x hcu_buffer_load<float,1>, 1 accumulator"),
    (5, "v5_child_ptr_x1_acc1_r128", "Child R07: 128 rounds, 1x plain ptr X[...], 1 accumulator"),
    (6, "v6_ptr_x2_acc2_r64", "Plain Vector: 64 rounds, plain const float2* X, 2 accumulators"),
]


def find_tl_include() -> Path:
    for cand in [
        ROOT / "third_party/tilelang/src",
        ROOT / "third_party/TileLang-Hygon/src",
    ]:
        if (cand / "tl_templates/hcu/reduce.h").is_file():
            return cand
    for hit in ROOT.rglob("tl_templates/hcu/reduce.h"):
        return hit.parent.parent.parent
    raise FileNotFoundError("Cannot locate tl_templates/hcu/reduce.h")


def compile_and_inspect_isa() -> dict:
    tl_inc = find_tl_include()
    hip_src = OUT / "r07_ablation.hip"
    so_path = OUT / "r07_ablation.so"
    asm_path = OUT / "r07_ablation.s"

    subprocess.run([
        "hipcc", "-x", "hip", "-std=c++17", "--offload-arch=gfx936", "-O3", "-Wno-return-type",
        "-fPIC", "-shared", f"-I{tl_inc}", str(hip_src), "-o", str(so_path),
    ], check=True, cwd=OUT)

    subprocess.run([
        "hipcc", "-x", "hip", "-std=c++17", "--offload-arch=gfx936", "-O3", "-Wno-return-type",
        "--cuda-device-only", "-S", f"-I{tl_inc}", str(hip_src), "-o", str(asm_path),
    ], check=True, cwd=OUT)
    asm_text = asm_path.read_text(encoding="utf-8", errors="replace")
    (OUT / "r07_ablation.isa.txt").write_text(asm_text, encoding="utf-8")

    meta_pos = asm_text.find(".amdgpu_metadata")
    meta_section = asm_text[meta_pos:] if meta_pos != -1 else ""
    code_section = asm_text[:meta_pos] if meta_pos != -1 else asm_text

    isa_stats = {}
    for _, name, _ in VARIANTS:
        m_blk = re.search(rf"^{name}:.*?\n(.*?)(?=^\.Lfunc_end)", code_section, re.M | re.S)
        body = m_blk.group(1) if m_blk else ""
        m_meta = re.search(rf"\.name:\s+{name}\b.*?(?=\.name:|\.\.\.|\Z)", meta_section, re.S)
        meta_txt = m_meta.group(0) if m_meta else ""
        def _mint(key):
            mm = re.search(rf"{key}:\s+(\d+)", meta_txt)
            return int(mm.group(1)) if mm else None

        isa_stats[name] = {
            "vgpr_count": _mint(r"\.vgpr_count"),
            "sgpr_count": _mint(r"\.sgpr_count"),
            "vgpr_spill_count": _mint(r"\.vgpr_spill_count"),
            "group_segment_fixed_size": _mint(r"\.group_segment_fixed_size"),
            "private_segment_fixed_size": _mint(r"\.private_segment_fixed_size"),
            "buffer_load_dwordx2": len(re.findall(r"\bbuffer_load_dwordx2\b", body)),
            "buffer_load_dword": len(re.findall(r"\bbuffer_load_dword\b", body)),
            "global_load_dwordx2": len(re.findall(r"\bglobal_load_dwordx2\b", body)),
            "global_load_dword": len(re.findall(r"\bglobal_load_dword\b", body)),
            "flat_load_dwordx2": len(re.findall(r"\bflat_load_dwordx2\b", body)),
            "flat_load_dword": len(re.findall(r"\bflat_load_dword\b", body)),
            "s_waitcnt": len(re.findall(r"\bs_waitcnt\b", body)),
            "v_add_f32": len(re.findall(r"\bv_add_f32", body)),
            "s_barrier": len(re.findall(r"\bs_barrier\b", body)),
            "total_instructions": len([ln for ln in body.splitlines() if re.match(r"^\t[a-z][a-z0-9_]+\b", ln)]),
        }
    (OUT / "isa_and_resources.json").write_text(json.dumps(isa_stats, indent=2) + "\n", encoding="utf-8")
    return isa_stats


def worker_correctness_and_pair(mode: str, pair_vid: int, out_json: Path) -> None:
    import torch
    from runner.timing import benchmark_weekly_pair

    os.sched_setaffinity(0, set(CPU))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ctypes.CDLL(str(OUT / "r07_ablation.so"))
    lib.launch_variant.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_variant.restype = ctypes.c_int

    def make_call(vid: int, x: torch.Tensor):
        def _call():
            y = torch.empty((4, 1), dtype=torch.float32, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = lib.launch_variant(vid, x.data_ptr(), y.data_ptr(), stream)
            if rc != 0:
                raise RuntimeError(f"hipLaunchKernelGGL error {rc}")
            return y
        return _call

    if mode == "correctness":
        g = torch.Generator(device="cpu").manual_seed(2026)
        x_unif = torch.empty((4, 16384), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()
        x_ones = torch.ones((4, 16384), dtype=torch.float32, device="cuda")
        x_canc = torch.zeros((4, 16384), dtype=torch.float32, device="cuda")
        x_canc[:, 0] = 1e6
        x_canc[:, 1] = 1.0
        x_canc[:, 2] = -1e6
        x_tail = torch.zeros((4, 16384), dtype=torch.float32, device="cuda")
        x_tail[:, -1] = 7.5
        cases = [("uniform_s2026", x_unif), ("ones", x_ones), ("cancellation", x_canc), ("tail_col16383", x_tail)]
        results = {}
        with torch.inference_mode():
            for vid, name, _ in VARIANTS:
                c_res = {}
                for cname, x in cases:
                    x_orig = x.clone()
                    ref = torch.sum(x, dim=-1, keepdim=True)
                    y1 = make_call(vid, x)()
                    torch.cuda.synchronize()
                    y1_snap = y1.clone()
                    # Lifecycle check: 2nd call must not overwrite y1
                    _ = make_call(vid, x_ones)()
                    torch.cuda.synchronize()
                    assert torch.equal(x, x_orig), f"{name} mutated input"
                    assert torch.equal(y1, y1_snap), f"{name} violated output lifecycle"
                    err = float((y1 - ref).abs().max().item())
                    ok = bool(torch.allclose(y1, ref, atol=1e-4, rtol=1e-4))
                    c_res[cname] = {"passed": ok, "max_abs_err": err}
                    assert ok, f"{name} failed {cname}: max_abs_err={err}"
                results[name] = c_res
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return

    if mode == "pair":
        g = torch.Generator(device="cpu").manual_seed(2026)
        x = torch.empty((4, 16384), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()
        with torch.inference_mode():
            res = benchmark_weekly_pair(make_call(0, x), make_call(pair_vid, x))
        ref_s = res["reference"]["wall_group_mean_us"]["samples_us"]
        cnd_s = res["candidate"]["wall_group_mean_us"]["samples_us"]
        ref_med, cnd_med = statistics.median(ref_s), statistics.median(cnd_s)
        q_r = statistics.quantiles(ref_s, n=4, method="inclusive")
        q_c = statistics.quantiles(cnd_s, n=4, method="inclusive")
        p90_r = statistics.quantiles(ref_s, n=10, method="inclusive")[8]
        p90_c = statistics.quantiles(cnd_s, n=10, method="inclusive")[8]
        payload = {
            "variant_id": pair_vid,
            "variant_name": VARIANTS[pair_vid][1],
            "ref_median_us": round(ref_med, 4),
            "cand_median_us": round(cnd_med, 4),
            "ref_p90_us": round(p90_r, 4),
            "cand_p90_us": round(p90_c, 4),
            "speedup_vs_v0": round(ref_med / cnd_med, 6),
            "slowdown_vs_v0": round(cnd_med / ref_med, 6),
            "max_relative_iqr": round(max((q_r[2] - q_r[0]) / ref_med, (q_c[2] - q_c[0]) / cnd_med), 6),
            "ref_event_median_us": round(statistics.median(res["reference"]["event_single_us"]["samples_us"]), 4),
            "cand_event_median_us": round(statistics.median(res["candidate"]["event_single_us"]["samples_us"]), 4),
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return

    if mode == "profile_run":
        g = torch.Generator(device="cpu").manual_seed(2026)
        x = torch.empty((4, 16384), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()
        call = make_call(pair_vid, x)
        with torch.inference_mode():
            for _ in range(5):
                call()
            torch.cuda.synchronize()
            for _ in range(20):
                call()
            torch.cuda.synchronize()


def run_all() -> None:
    os.sched_setaffinity(0, set(CPU))
    isa_stats = compile_and_inspect_isa()
    mapping = json.loads((ROOT / "env/device_mapping.json").read_bytes())["devices"]
    slot = ROOT / "results/source_optimization" / (".card-" + PCI.replace(":", "_") + ".lock")

    def run_on_hcu7(cmd: list[str], cwd: Path = ROOT):
        with device_slot(slot, wait_seconds=60):
            fresh = scan(mapping, samples=3, interval=0.2)
            row = choose([x if x["pci_bus_id"] == PCI else {**x, "samples": []} for x in fresh], min_free_bytes=8 * 2**30, max_busy=10)
            env = binding_environment(row)
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
            return subprocess.run(cmd, env=env, cwd=cwd, check=True, capture_output=True, text=True, timeout=300)

    # 1. Correctness gate
    run_on_hcu7([sys.executable, str(OUT / "run_r07_ablation.py"), "--worker", "correctness", "--vid", "0", "--out", str(OUT / "correctness.json")])

    # 2. A/A calibration (V0 vs V0)
    run_on_hcu7([sys.executable, str(OUT / "run_r07_ablation.py"), "--worker", "pair", "--vid", "0", "--out", str(OUT / "aa_v0.json")])
    aa = json.loads((OUT / "aa_v0.json").read_text())
    noise = max(aa["speedup_vs_v0"], 1.0 / aa["speedup_vs_v0"]) - 1.0
    min_gain = max(0.03, 3.0 * noise)

    # 3. 3-window paired timing for V1..V6 vs V0
    paired_all = {}
    for vid, name, desc in VARIANTS[1:]:
        wins = []
        for wlabel in ("screen", "confirm-1", "confirm-2"):
            wp = OUT / f"pair_{name}_{wlabel}.json"
            run_on_hcu7([sys.executable, str(OUT / "run_r07_ablation.py"), "--worker", "pair", "--vid", str(vid), "--out", str(wp)])
            wins.append({"window": wlabel, **json.loads(wp.read_text())})
        paired_all[name] = wins

    # 4. 20-call hipprof isolated kernel duration for V0..V6
    prof_dir = OUT / "profiles"
    prof_dir.mkdir(exist_ok=True)
    hipprof_bin = shutil.which("hipprof") or "/opt/dtk-25.04.2/bin/hipprof"
    prof_stats = {}
    for vid, name, _ in VARIANTS:
        vdir = prof_dir / name
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True)
        run_on_hcu7([
            hipprof_bin, "--hip-trace", "-o", str(vdir / "trace"),
            sys.executable, str(OUT / "run_r07_ablation.py"), "--worker", "profile_run", "--vid", str(vid), "--out", str(vdir / "dummy.json"),
        ], cwd=vdir)
        # Parse kernel CSV generated by hipprof
        kcsvs = sorted(vdir.glob("*kernel*.csv"))
        samples_us = []
        if kcsvs:
            with kcsvs[0].open("r", encoding="utf-8", errors="replace") as fp:
                reader = csv.DictReader(fp)
                for r in reader:
                    kname = r.get("KernelName") or r.get("Name") or ""
                    if name in kname:
                        dur = r.get("DurationNs") or r.get("Duration(ns)")
                        if dur is None and r.get("BeginNs") and r.get("EndNs"):
                            dur = float(r["EndNs"]) - float(r["BeginNs"])
                        if dur is not None:
                            samples_us.append(float(dur) / 1000.0)
        # Drop the 5 warmup launches, take last 20 launches
        measured = samples_us[-20:] if len(samples_us) >= 20 else samples_us
        prof_stats[name] = {
            "total_launches_seen": len(samples_us),
            "measured_count": len(measured),
            "kernel_median_us": round(statistics.median(measured), 4) if measured else None,
            "kernel_p90_us": round(statistics.quantiles(measured, n=10, method="inclusive")[8], 4) if len(measured) >= 10 else None,
            "samples_us": [round(x, 4) for x in measured],
        }

    # 5. Assemble consolidated summary JSON & CSV
    rows = []
    for vid, name, desc in VARIANTS:
        isa = isa_stats[name]
        pr = prof_stats[name]
        if vid == 0:
            wall_med = aa["ref_median_us"]
            evt_med = aa["ref_event_median_us"]
            spd_str = "1.0000"
            slow_str = "1.0000"
            wins_str = "baseline (A/A)"
        else:
            ws = paired_all[name]
            wall_med = round(statistics.median([w["cand_median_us"] for w in ws]), 4)
            evt_med = round(statistics.median([w["cand_event_median_us"] for w in ws]), 4)
            spd_str = f"{statistics.median([w['speedup_vs_v0'] for w in ws]):.4f}"
            slow_str = f"{statistics.median([w['slowdown_vs_v0'] for w in ws]):.4f}"
            wins_str = "|".join(f"{w['speedup_vs_v0']:.3f}" for w in ws)
        rows.append({
            "vid": vid,
            "variant": name,
            "description": desc,
            "vgpr": isa["vgpr_count"],
            "sgpr": isa["sgpr_count"],
            "lds_bytes": isa["group_segment_fixed_size"],
            "buf_ld_x2": isa["buffer_load_dwordx2"],
            "buf_ld_x1": isa["buffer_load_dword"],
            "glob_ld_x2": isa["global_load_dwordx2"],
            "glob_ld_x1": isa["global_load_dword"],
            "flat_ld_x1": isa["flat_load_dword"],
            "s_waitcnt": isa["s_waitcnt"],
            "v_add_f32": isa["v_add_f32"],
            "hipprof_kernel_median_us": pr["kernel_median_us"],
            "hipprof_kernel_p90_us": pr["kernel_p90_us"],
            "event_single_median_us": evt_med,
            "wall_full_call_median_us": wall_med,
            "speedup_vs_v0": spd_str,
            "slowdown_vs_v0": slow_str,
            "three_window_speedups": wins_str,
        })

    with (OUT / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "pci": PCI, "shape": "R07 [4, 16384]", "grid_block": "4 blocks x 128 threads",
        "aa_noise": round(noise, 6), "min_gain_threshold": round(min_gain, 6),
        "variants": rows, "paired_windows": paired_all, "hipprof": prof_stats,
    }
    (OUT / "ablation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in rows:
        print(f"V{r['vid']} {r['variant']:26s} | kernel={str(r['hipprof_kernel_median_us']):>6s}us | event={r['event_single_median_us']:>6.2f}us | wall={r['wall_full_call_median_us']:>6.2f}us | slow={r['slowdown_vs_v0']}x | buf2={r['buf_ld_x2']} buf1={r['buf_ld_x1']} g2={r['glob_ld_x2']} g1={r['glob_ld_x1']} f1={r['flat_ld_x1']} wait={r['s_waitcnt']} vgpr={r['vgpr']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=("correctness", "pair", "profile_run"))
    p.add_argument("--vid", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    if args.worker:
        worker_correctness_and_pair(args.worker, args.vid, Path(args.out))
    else:
        run_all()
