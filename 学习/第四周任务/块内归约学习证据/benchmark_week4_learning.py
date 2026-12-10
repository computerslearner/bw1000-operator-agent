"""Week 4 personal learning runner on BW1000 HCU7 (Step 1: correctness+sync; Step 2: timing+breakdown)."""
import argparse, csv, ctypes, json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path

from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device_pool import binding_environment, choose, scan

LOUT = ROOT / "results/learning/week4_reducesum_hip"
PCI = "0000:9e:00.0"
CPU = [100, 101, 102, 103]


def compile_hip() -> Path:
    src = LOUT / "reduce_sum_block.hip.cpp"
    so = LOUT / "reduce_sum_block.so"
    subprocess.run([
        "hipcc", "-x", "hip", "-std=c++17", "--offload-arch=gfx936", "-O3",
        "-fPIC", "-shared", str(src), "-o", str(so),
    ], check=True, cwd=LOUT)
    return so


def _run_on_hcu7(args: list[str], cwd: Path = ROOT):
    mapping = json.loads((ROOT / "env/device_mapping.json").read_bytes())["devices"]
    slot = ROOT / "results/source_optimization" / (".card-" + PCI.replace(":", "_") + ".lock")
    with device_slot(slot, wait_seconds=60):
        fresh = scan(mapping, samples=3, interval=0.2)
        row = choose([x if x["pci_bus_id"] == PCI else {**x, "samples": []} for x in fresh], min_free_bytes=8 * 2**30, max_busy=10)
        env = binding_environment(row)
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
        return subprocess.run(args, env=env, cwd=cwd, check=True)


def worker_verify(block_threads: int) -> None:
    import torch
    os.sched_setaffinity(0, set(CPU))
    lib = ctypes.CDLL(str(LOUT / "reduce_sum_block.so"))
    lib.launch_reduce_sum_block.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    lib.launch_reduce_sum_block.restype = ctypes.c_int
    lib.launch_reduce_sum_nosync_demo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.launch_reduce_sum_nosync_demo.restype = ctypes.c_int
    lib.launch_fp32_assoc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_fp32_assoc.restype = ctypes.c_int

    def run_hip(x: torch.Tensor) -> torch.Tensor:
        y = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        rc = lib.launch_reduce_sum_block(x.data_ptr(), y.data_ptr(), x.shape[0], x.shape[1], block_threads, torch.cuda.current_stream().cuda_stream)
        assert rc == 0, f"HIP launch error {rc}"
        return y

    g = torch.Generator(device="cpu").manual_seed(2026)
    cases = [
        ("divisible_256x256", "整除 (cols=256, 256%128==0)", torch.empty((256, 256), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()),
        ("non_divisible_128x4097", "非整除尾部 (cols=4097, 4097%128==1)", torch.empty((128, 4097), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()),
        ("non_divisible_small_3x33", "短行非整除 (cols=33 < block=128, 95个线程局部和为0)", torch.arange(1, 100, dtype=torch.float32).reshape(3, 33).cuda()),
        ("all_zeros_16x1003", "全零输入 (16x1003)", torch.zeros((16, 1003), dtype=torch.float32, device="cuda")),
        ("pos_neg_cancel_4x1003", "正负数与大数抵消 (含 +1e6 / +1 / -1e6)", None),
    ]
    x_pn = torch.empty((4, 1003), dtype=torch.float32).uniform_(-50.0, 50.0, generator=g).cuda()
    x_pn[0].zero_(); x_pn[0, 0] = 1e6; x_pn[0, 1] = 1.0; x_pn[0, 2] = -1e6
    cases[-1] = (cases[-1][0], cases[-1][1], x_pn)

    report = {"pci": PCI, "block_threads": block_threads, "cases": [], "fp32_associativity": {}, "nosync_demo": {}}
    with torch.inference_mode():
        for cid, desc, x in cases:
            x_orig = x.clone()
            ref = torch.sum(x, dim=-1)
            out = run_hip(x)
            torch.cuda.synchronize()
            assert torch.equal(x, x_orig), "input mutated"
            abs_err = float((out - ref).abs().max().item())
            rel_err = float(((out - ref).abs() / ref.abs().clamp_min(1e-6)).max().item())
            ok = bool(torch.allclose(out, ref, atol=1e-4, rtol=1e-4))
            report["cases"].append({"case_id": cid, "category": desc, "shape": list(x.shape), "passed": ok, "max_abs_err": abs_err, "max_rel_err": rel_err})
            print(f"[CASE] {cid:26s} shape={str(list(x.shape)):12s} passed={ok} max_abs={abs_err:.3e}")

        # FP32 associativity demo
        x_asc = torch.tensor([1e8, 1.0, -1e8], dtype=torch.float32, device="cuda")
        y_asc = torch.empty((2,), dtype=torch.float32, device="cuda")
        lib.launch_fp32_assoc(x_asc.data_ptr(), y_asc.data_ptr(), torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        report["fp32_associativity"] = {"input": [1e8, 1.0, -1e8], "((1e8+1)+(-1e8))": float(y_asc[0].item()), "((1e8+(-1e8))+1)": float(y_asc[1].item())}
        print(f"[FP32_ASSOC] ((1e8+1)+(-1e8))={y_asc[0].item():.0f} vs ((1e8+(-1e8))+1)={y_asc[1].item():.0f}")

        # Safe wave64 nosync demo (256 rows x 16384 cols of 1.0 -> expected 16384.0)
        x_ns = torch.ones((256, 16384), dtype=torch.float32, device="cuda")
        y_ns = torch.empty((256,), dtype=torch.float32, device="cuda")
        mismatches = 0
        for _ in range(10):
            lib.launch_reduce_sum_nosync_demo(x_ns.data_ptr(), y_ns.data_ptr(), 256, 16384, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            mismatches += int((y_ns != 16384.0).sum().item())
        report["nosync_demo"] = {"trials": 10, "rows_per_trial": 256, "total_row_checks": 2560, "mismatches_observed": mismatches, "note": "Removing __syncthreads() creates a cross-wave64 data race in LDS even when hardware scheduling occasionally hides it."}
        print(f"[NOSYNC_DEMO] mismatches={mismatches}/2560 (cross-wave64 race)")

    (LOUT / "step1_correctness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def worker_benchmark(block_threads: int, warmup: int, repeats: int) -> None:
    import torch
    os.sched_setaffinity(0, set(CPU))
    torch.set_num_threads(1)
    lib = ctypes.CDLL(str(LOUT / "reduce_sum_block.so"))
    lib.launch_reduce_sum_block.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    lib.launch_reduce_sum_block.restype = ctypes.c_int

    shapes = [("R04_128x1024", 128, 1024), ("R06_128x4097", 128, 4097), ("R07_4x16384", 4, 16384), ("R08_256x256", 256, 256)]
    raw_rows = []
    summary_rows = []

    with torch.inference_mode():
        for sid, m, n in shapes:
            g = torch.Generator(device="cpu").manual_seed(2026)
            x = torch.empty((m, n), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()
            stream = torch.cuda.current_stream()

            def call_hip_full():
                y = torch.empty((m,), dtype=torch.float32, device=x.device)
                lib.launch_reduce_sum_block(x.data_ptr(), y.data_ptr(), m, n, block_threads, stream.cuda_stream)
                return y

            y_pre = torch.empty((m,), dtype=torch.float32, device=x.device)
            def call_hip_prealloc():
                lib.launch_reduce_sum_block(x.data_ptr(), y_pre.data_ptr(), m, n, block_threads, stream.cuda_stream)
                return y_pre

            def call_torch_full():
                return torch.sum(x, dim=-1)

            for impl, fn in (("hip_block_full", call_hip_full), ("hip_block_prealloc_only", call_hip_prealloc), ("pytorch_sum_full", call_torch_full)):
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                ev_us = []
                wall_us = []
                for idx in range(repeats):
                    s_ev = torch.cuda.Event(enable_timing=True)
                    e_ev = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter_ns()
                    s_ev.record(stream)
                    fn()
                    e_ev.record(stream)
                    e_ev.synchronize()
                    t1 = time.perf_counter_ns()
                    eu = float(s_ev.elapsed_time(e_ev)) * 1000.0
                    wu = (t1 - t0) / 1000.0
                    ev_us.append(eu)
                    wall_us.append(wu)
                    raw_rows.append({"shape_id": sid, "M": m, "N": n, "impl": impl, "sample_idx": idx, "event_us": round(eu, 4), "wall_us": round(wu, 4)})
                # Also measure batched wall (50 calls per group x 15 groups) matching weekly protocol
                grp_wall = []
                for _ in range(15):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter_ns()
                    for _ in range(50):
                        fn()
                    torch.cuda.synchronize()
                    grp_wall.append((time.perf_counter_ns() - t0) / 1000.0 / 50.0)
                summary_rows.append({
                    "shape_id": sid, "M": m, "N": n, "impl": impl, "warmup": warmup, "repeats": repeats,
                    "event_median_us": round(statistics.median(ev_us), 4),
                    "event_p90_us": round(statistics.quantiles(ev_us, n=10, method="inclusive")[8], 4),
                    "wall_batch50_median_us": round(statistics.median(grp_wall), 4),
                    "wall_batch50_p90_us": round(statistics.quantiles(grp_wall, n=10, method="inclusive")[8], 4),
                    "wall_single_sync_median_us": round(statistics.median(wall_us), 4),
                })

    with (LOUT / "step2_event_raw_samples.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)
    with (LOUT / "step2_benchmark_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    for r in summary_rows:
        print(f"[BENCH] {r['shape_id']:14s} {r['impl']:24s} | event_med={r['event_median_us']:>6.2f}us p90={r['event_p90_us']:>6.2f} | batch50_wall={r['wall_batch50_median_us']:>6.2f}us (p90={r['wall_batch50_p90_us']:>6.2f})")


def worker_profile_r06(block_threads: int) -> None:
    import torch
    lib = ctypes.CDLL(str(LOUT / "reduce_sum_block.so"))
    lib.launch_reduce_sum_block.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    lib.launch_reduce_sum_block.restype = ctypes.c_int
    g = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.empty((128, 4097), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g).cuda()
    stream = torch.cuda.current_stream()
    with torch.inference_mode():
        for _ in range(5):
            y = torch.empty((128,), dtype=torch.float32, device=x.device)
            lib.launch_reduce_sum_block(x.data_ptr(), y.data_ptr(), 128, 4097, block_threads, stream.cuda_stream)
        torch.cuda.synchronize()
        for _ in range(20):
            y = torch.empty((128,), dtype=torch.float32, device=x.device)
            lib.launch_reduce_sum_block(x.data_ptr(), y.data_ptr(), 128, 4097, block_threads, stream.cuda_stream)
        torch.cuda.synchronize()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("step1_verify", "step2_bench", "worker_verify", "worker_bench", "worker_profile_r06"))
    p.add_argument("--threads", type=int, default=128)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=150)
    args = p.parse_args()
    if args.step == "step1_verify":
        compile_hip()
        _run_on_hcu7([sys.executable, str(LOUT / "benchmark_week4_learning.py"), "worker_verify", "--threads", str(args.threads)])
    elif args.step == "step2_bench":
        compile_hip()
        _run_on_hcu7([sys.executable, str(LOUT / "benchmark_week4_learning.py"), "worker_bench", "--threads", str(args.threads), "--warmup", str(args.warmup), "--repeats", str(args.repeats)])
        pdir = LOUT / "hipprof_r06"
        if pdir.exists():
            shutil.rmtree(pdir)
        pdir.mkdir()
        hipprof_bin = shutil.which("hipprof") or "/opt/dtk-25.04.2/bin/hipprof"
        _run_on_hcu7([hipprof_bin, "--hip-trace", "-o", str(pdir / "trace"), sys.executable, str(LOUT / "benchmark_week4_learning.py"), "worker_profile_r06", "--threads", str(args.threads)], cwd=pdir)
        print("STEP2_DONE")
    elif args.step == "worker_verify":
        worker_verify(args.threads)
    elif args.step == "worker_bench":
        worker_benchmark(args.threads, args.warmup, args.repeats)
    elif args.step == "worker_profile_r06":
        worker_profile_r06(args.threads)


if __name__ == "__main__":
    main()
