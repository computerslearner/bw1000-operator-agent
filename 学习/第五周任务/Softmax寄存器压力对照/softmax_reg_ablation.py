"""Week 5 Optional Experiment: TileLang Softmax Register Pressure Ablation on BW1000.

Compares three pure TileLang FP16-in / FP32-accum / FP16-out Softmax strategies across
increasing row lengths (N = 1024, 4096, 8192, 16384):
  1. local_cache  : caches full row in per-thread FP32 fragment (1 read, 1 exp; high VGPR/spill at long N)
  2. reread_3pass : fixed 256-elem tile, 3 global reads + 2 exp passes (constant low VGPR, 0 spill)
  3. online_2pass : fixed 256-elem tile, Online Softmax rescaling in 2 global reads + 2 exp passes (constant low VGPR)

Collects:
  - Multi-seed + odd-width (64x4097) + large-offset/spike numerical correctness + row-sum check
  - Same-card A/A stability calibration + 3 independent subprocess paired timing windows
    against BOTH `torch.softmax(x.float(), dim=-1).half()` (with explicit FP16<->FP32 cast)
    AND `torch.softmax(x, dim=-1)` (native FP16 call, no external cast)
  - Triple hipprof PMC (--pmc, --pmc-read, --pmc-write) for VGPR/SGPR/LDS/scratch/L2 read amplification
  - Static gfx936 compiled HIP + ISA inspection (`v_exp_f32`, `scratch_load/store` counts)
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

SHAPES = [
    ("S_1024", 512, 1024),
    ("M_4096", 512, 4096),
    ("L_8192", 512, 8192),
    ("XL_16384", 256, 16384),
]

STRATEGIES = ("local_cache", "reread_3pass", "online_2pass")


def build_softmax_kernel(strategy: str, m: int, n: int, *, tile: int = 256, threads: int = 256):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    if strategy == "local_cache":
        width = max(threads, 1 << (n - 1).bit_length())

        @T.prim_func
        def main_cache(X: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
            with T.Kernel(m, threads=threads) as row:
                buf = T.alloc_fragment((width,), "float32")
                row_max = T.alloc_fragment((1,), "float32")
                row_sum = T.alloc_fragment((1,), "float32")
                for i in T.Parallel(width):
                    buf[i] = T.if_then_else(i < n, T.Cast("float32", X[row, i]), T.float32(-1e30))
                T.reduce_max(buf, row_max, dim=0)
                for i in T.Parallel(width):
                    buf[i] = T.if_then_else(i < n, T.exp(buf[i] - row_max[0]), T.float32(0.0))
                T.reduce_sum(buf, row_sum, dim=0)
                for i in T.Parallel(width):
                    if i < n:
                        Y[row, i] = T.Cast("float16", buf[i] / row_sum[0])

        return tilelang.compile(main_cache, target={"kind": "hcu", "mcpu": arch})

    if strategy == "reread_3pass":
        num_tiles = (n + tile - 1) // tile

        @T.prim_func
        def main_reread(X: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
            with T.Kernel(m, threads=threads) as row:
                tbuf = T.alloc_fragment((tile,), "float32")
                tmax = T.alloc_fragment((1,), "float32")
                tsum = T.alloc_fragment((1,), "float32")
                rmax = T.alloc_fragment((1,), "float32")
                rsum = T.alloc_fragment((1,), "float32")
                for i in T.Parallel(1):
                    rmax[i] = T.float32(-1e30)
                    rsum[i] = T.float32(0.0)

                # Pass 1: global row max (read #1)
                for kt in T.serial(num_tiles):
                    base = kt * tile
                    for i in T.Parallel(tile):
                        col = base + i
                        tbuf[i] = T.if_then_else(col < n, T.Cast("float32", X[row, col]), T.float32(-1e30))
                    T.reduce_max(tbuf, tmax, dim=0)
                    for i in T.Parallel(1):
                        rmax[i] = T.max(rmax[i], tmax[i])

                # Pass 2: denominator sum (read #2, exp #1)
                for kt in T.serial(num_tiles):
                    base = kt * tile
                    for i in T.Parallel(tile):
                        col = base + i
                        tbuf[i] = T.if_then_else(
                            col < n,
                            T.exp(T.Cast("float32", X[row, col]) - rmax[0]),
                            T.float32(0.0),
                        )
                    T.reduce_sum(tbuf, tsum, dim=0)
                    for i in T.Parallel(1):
                        rsum[i] = rsum[i] + tsum[i]

                # Pass 3: normalize & store (read #3, exp #2)
                for kt in T.serial(num_tiles):
                    base = kt * tile
                    for i in T.Parallel(tile):
                        col = base + i
                        if col < n:
                            val = T.exp(T.Cast("float32", X[row, col]) - rmax[0]) / rsum[0]
                            Y[row, col] = T.Cast("float16", val)

        return tilelang.compile(main_reread, target={"kind": "hcu", "mcpu": arch})

    if strategy == "online_2pass":
        num_tiles = (n + tile - 1) // tile

        @T.prim_func
        def main_online(X: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
            with T.Kernel(m, threads=threads) as row:
                tbuf = T.alloc_fragment((tile,), "float32")
                tmax = T.alloc_fragment((1,), "float32")
                tsum = T.alloc_fragment((1,), "float32")
                rmax = T.alloc_fragment((1,), "float32")
                rsum = T.alloc_fragment((1,), "float32")
                prev_max = T.alloc_fragment((1,), "float32")
                for i in T.Parallel(1):
                    rmax[i] = T.float32(-1e30)
                    rsum[i] = T.float32(0.0)

                # Pass 1: online rescaled max + sum in a single global read (read #1, exp #1)
                for kt in T.serial(num_tiles):
                    base = kt * tile
                    for i in T.Parallel(tile):
                        col = base + i
                        tbuf[i] = T.if_then_else(col < n, T.Cast("float32", X[row, col]), T.float32(-1e30))
                    T.reduce_max(tbuf, tmax, dim=0)
                    for i in T.Parallel(1):
                        prev_max[i] = rmax[i]
                        rmax[i] = T.max(rmax[i], tmax[i])
                    for i in T.Parallel(tile):
                        col = base + i
                        tbuf[i] = T.if_then_else(col < n, T.exp(tbuf[i] - rmax[0]), T.float32(0.0))
                    T.reduce_sum(tbuf, tsum, dim=0)
                    for i in T.Parallel(1):
                        rsum[i] = rsum[i] * T.exp(prev_max[i] - rmax[i]) + tsum[i]

                # Pass 2: normalize & store (read #2, exp #2)
                for kt in T.serial(num_tiles):
                    base = kt * tile
                    for i in T.Parallel(tile):
                        col = base + i
                        if col < n:
                            val = T.exp(T.Cast("float32", X[row, col]) - rmax[0]) / rsum[0]
                            Y[row, col] = T.Cast("float16", val)

        return tilelang.compile(main_online, target={"kind": "hcu", "mcpu": arch})

    raise ValueError(f"Unknown strategy {strategy!r}")


def _call_kernel(fn, x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    fn(x, y)
    return y


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def worker_correctness(out_json: Path) -> None:
    results = {}
    test_shapes = list(SHAPES) + [("ODD_4097", 64, 4097)]
    for strat in STRATEGIES:
        strat_res = {"passed": True, "checks": 0, "max_abs_err": 0.0, "max_rowsum_err": 0.0, "details": []}
        for sid, m, n in test_shapes:
            fn = build_softmax_kernel(strat, m, n)
            cases = []
            for seed in (2026, 2027):
                torch.manual_seed(seed)
                cases.append((f"{sid}_rand_{seed}", torch.randn((m, n), device="cuda", dtype=torch.float16) * 2.0))
            if sid in ("M_4096", "ODD_4097"):
                torch.manual_seed(2028)
                x_shift = torch.randn((m, n), device="cuda", dtype=torch.float16) * 3.0 + 18.0
                x_shift[:, -1] = 28.0
                cases.append((f"{sid}_shift_spike", x_shift))
                cases.append((f"{sid}_zeros", torch.zeros((m, n), device="cuda", dtype=torch.float16)))
            for cname, x in cases:
                x0 = x.clone()
                y = _call_kernel(fn, x)
                torch.cuda.synchronize()
                assert torch.equal(x, x0), f"{strat}/{cname}: input mutated"
                ref = torch.softmax(x0.float(), dim=-1).half()
                assert torch.isfinite(y).all(), f"{strat}/{cname}: non-finite output"
                assert bool((y >= 0).all().item()), f"{strat}/{cname}: negative output"
                err = (y.float() - ref.float()).abs()
                tol = 1e-3 + 1e-3 * ref.float().abs()
                max_abs = float(err.max().item())
                row_err = float((y.float().sum(dim=-1) - 1.0).abs().max().item())
                ok = (not bool((err > tol).any().item())) and (row_err <= 2e-3)
                strat_res["checks"] += 1
                strat_res["max_abs_err"] = max(strat_res["max_abs_err"], max_abs)
                strat_res["max_rowsum_err"] = max(strat_res["max_rowsum_err"], row_err)
                if not ok:
                    strat_res["passed"] = False
                strat_res["details"].append(
                    {"case": cname, "ok": ok, "max_abs_err": round(max_abs, 6), "max_rowsum_err": round(row_err, 6)}
                )
        results[strat] = strat_res
    _save_json(out_json, results)


def _time_pair(fn_a, fn_b, groups: int = 7, reps: int = 30) -> tuple[dict, dict]:
    for _ in range(8):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    sa, sb = [], []
    for g in range(groups):
        order = [(fn_a, sa), (fn_b, sb)] if g % 2 == 0 else [(fn_b, sb), (fn_a, sa)]
        for fn, bkt in order:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter_ns()
            bkt.append((t1 - t0) / 1000.0 / reps)

    def _stats(vals):
        s = sorted(vals)
        med = float(statistics.median(s))
        p90 = float(s[max(0, math.ceil(0.9 * len(s)) - 1)])
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        return {"median_us": round(med, 3), "p90_us": round(p90, 3), "rel_iqr": round((q3 - q1) / max(med, 1e-6), 5)}

    return _stats(sa), _stats(sb)


def worker_time_window(mode: str, seed: int, out_json: Path) -> None:
    out = {"mode": mode, "seed": seed, "shapes": {}}
    for sid, m, n in SHAPES:
        torch.manual_seed(seed)
        x = torch.randn((m, n), device="cuda", dtype=torch.float16) * 2.0
        reps = 40 if n <= 4096 else 25

        if mode == "aa":
            fn = build_softmax_kernel("reread_3pass", m, n)
            a, b = _time_pair(lambda: _call_kernel(fn, x), lambda: _call_kernel(fn, x), reps=reps)
            spd = a["median_us"] / max(b["median_us"], 1e-6)
            out["shapes"][sid] = {"ref": a, "cand": b, "speedup": round(spd, 5), "aa_d": round(max(spd, 1.0 / spd) - 1.0, 5)}
        else:
            fns = {st: build_softmax_kernel(st, m, n) for st in STRATEGIES}
            shape_rec = {}
            # Pair local_cache and online_2pass directly against reread_3pass
            for st in ("local_cache", "online_2pass"):
                r_st, c_st = _time_pair(
                    lambda: _call_kernel(fns["reread_3pass"], x),
                    lambda f=fns[st]: _call_kernel(f, x),
                    reps=reps,
                )
                shape_rec[f"reread_vs_{st}"] = {
                    "reread": r_st,
                    "cand": c_st,
                    "reread_over_cand": round(r_st["median_us"] / max(c_st["median_us"], 1e-6), 4),
                }
            # Pair each strategy against BOTH PyTorch references
            for st in STRATEGIES:
                t_cast, c_cast = _time_pair(
                    lambda: torch.softmax(x.float(), dim=-1).half(),
                    lambda f=fns[st]: _call_kernel(f, x),
                    reps=reps,
                )
                t_nat, c_nat = _time_pair(
                    lambda: torch.softmax(x, dim=-1),
                    lambda f=fns[st]: _call_kernel(f, x),
                    reps=reps,
                )
                shape_rec[f"{st}_vs_torch_cast"] = {
                    "torch_cast": t_cast,
                    "cand": c_cast,
                    "torch_cast_over_cand": round(t_cast["median_us"] / max(c_cast["median_us"], 1e-6), 4),
                }
                shape_rec[f"{st}_vs_torch_native"] = {
                    "torch_native": t_nat,
                    "cand": c_nat,
                    "torch_native_over_cand": round(t_nat["median_us"] / max(c_nat["median_us"], 1e-6), 4),
                }
            out["shapes"][sid] = shape_rec
    _save_json(out_json, out)


def worker_profile_one(strategy: str, m: int, n: int, isa_out: Path | None = None) -> None:
    fn = build_softmax_kernel(strategy, m, n)
    if isa_out is not None:
        src = fn.get_kernel_source()
        isa_out.parent.mkdir(parents=True, exist_ok=True)
        hip_p = isa_out.with_suffix(".hip")
        hip_p.write_text(src, encoding="utf-8")
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        s_p = isa_out.with_suffix(".s")
        # Try compiling static ISA to count v_exp_f32 and scratch instructions
        dtk_inc = "/opt/dtk/include"
        tl_src = "/srv/shaowenjie-storage/hlk/third_party/tilelang-hygon/src"
        cmd = [
            "hipcc", "-S", "--cuda-device-only", f"--offload-arch={arch}", "-O3",
            f"-I{dtk_inc}", f"-I{tl_src}", str(hip_p), "-o", str(s_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        isa_info = {"compiled_s": p.returncode == 0}
        if p.returncode == 0 and s_p.is_file():
            asm = s_p.read_text(encoding="utf-8", errors="ignore")
            isa_info["v_exp_f32"] = len(re.findall(r"\bv_exp_f32\b", asm))
            isa_info["scratch_ops"] = len(re.findall(r"\b(?:scratch|buffer)_(?:load|store)_\w+.*\boffen\b|\bscratch_(?:load|store)_\w+", asm))
            m_vgpr = re.search(r"\.vgpr_count:\s*(\d+)", asm)
            m_sgpr = re.search(r"\.sgpr_count:\s*(\d+)", asm)
            m_scr = re.search(r"\.private_segment_fixed_size:\s*(\d+)", asm)
            m_lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", asm)
            isa_info["vgpr"] = int(m_vgpr.group(1)) if m_vgpr else None
            isa_info["sgpr"] = int(m_sgpr.group(1)) if m_sgpr else None
            isa_info["scratch_bytes"] = int(m_scr.group(1)) if m_scr else None
            isa_info["lds_bytes"] = int(m_lds.group(1)) if m_lds else None
        else:
            isa_info["hipcc_err"] = (p.stderr or "")[-400:]
        _save_json(isa_out, isa_info)
        return

    torch.manual_seed(2026)
    x = torch.randn((m, n), device="cuda", dtype=torch.float16) * 2.0
    for _ in range(3):
        _call_kernel(fn, x)
    torch.cuda.synchronize()
    for _ in range(12):
        _call_kernel(fn, x)
    torch.cuda.synchronize()


def run_all(out_dir: Path, repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, "/srv/shaowenjie-storage/hlk-learning/week5-opt-engine")
    from opt_engine.pmc_collector import collect_triple_pmc

    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()

    # 1. Correctness gate in fresh subprocess
    corr_p = out_dir / "correctness.json"
    subprocess.run([sys.executable, str(script), "--worker-correctness", "--out-json", str(corr_p)], check=True)
    corr = json.loads(corr_p.read_text(encoding="utf-8"))

    # 2. A/A calibration
    aa_p = out_dir / "000_aa.json"
    subprocess.run([sys.executable, str(script), "--worker-time", "--mode", "aa", "--seed", "2026", "--out-json", str(aa_p)], check=True)
    aa = json.loads(aa_p.read_text(encoding="utf-8"))
    max_aa_d = max(v["aa_d"] for v in aa["shapes"].values())
    gate_g = max(0.03, 3.0 * max_aa_d)

    # 3. 3 independent subprocess timing windows
    windows = []
    for idx, seed in enumerate((4001, 4002, 4003), 1):
        wp = out_dir / f"timing_w{idx}.json"
        subprocess.run([sys.executable, str(script), "--worker-time", "--mode", "pair", "--seed", str(seed), "--out-json", str(wp)], check=True)
        windows.append(json.loads(wp.read_text(encoding="utf-8")))

    # 4. Triple PMC + static ISA per (strategy, shape)
    profiles = {}
    for sid, m, n in SHAPES:
        profiles[sid] = {}
        logical_bytes = 2 * m * n  # FP16 single-pass input bytes
        for strat in STRATEGIES:
            pdir = out_dir / "profiles" / f"{sid}_{strat}"
            isa_p = pdir / "isa.json"
            subprocess.run(
                [sys.executable, str(script), "--worker-profile", "--strategy", strat, "--dims", f"{m},{n}", "--isa-out", str(isa_p)],
                check=False,
            )
            triple = collect_triple_pmc(
                worker_cmd=[sys.executable, str(script), "--worker-profile", "--strategy", strat, "--dims", f"{m},{n}"],
                out_dir=pdir,
                logical_input_bytes=logical_bytes,
                logical_output_bytes=logical_bytes,
            )
            k0 = (triple.get("kernels") or [{}])[0]
            isa_d = json.loads(isa_p.read_text(encoding="utf-8")) if isa_p.is_file() else {}
            profiles[sid][strat] = {"pmc": k0, "isa": isa_d}

    # Aggregate compact summary table
    summary_rows = []
    for sid, m, n in SHAPES:
        row = {"shape_id": sid, "m": m, "n": n, "strategies": {}}
        for strat in STRATEGIES:
            us_list = [w["shapes"][sid][f"{strat}_vs_torch_cast"]["cand"]["median_us"] for w in windows]
            p90_list = [w["shapes"][sid][f"{strat}_vs_torch_cast"]["cand"]["p90_us"] for w in windows]
            tc_spd = [w["shapes"][sid][f"{strat}_vs_torch_cast"]["torch_cast_over_cand"] for w in windows]
            tn_spd = [w["shapes"][sid][f"{strat}_vs_torch_native"]["torch_native_over_cand"] for w in windows]
            tc_us = [w["shapes"][sid][f"{strat}_vs_torch_cast"]["torch_cast"]["median_us"] for w in windows]
            tn_us = [w["shapes"][sid][f"{strat}_vs_torch_native"]["torch_native"]["median_us"] for w in windows]
            vs_rr = [1.0, 1.0, 1.0] if strat == "reread_3pass" else [w["shapes"][sid][f"reread_vs_{strat}"]["reread_over_cand"] for w in windows]
            pmc = profiles[sid][strat]["pmc"]
            isa = profiles[sid][strat]["isa"]
            row["strategies"][strat] = {
                "wall_median_us": round(statistics.median(us_list), 2),
                "wall_p90_us": round(statistics.median(p90_list), 2),
                "reread_over_cand_range": [round(min(vs_rr), 3), round(max(vs_rr), 3)],
                "torch_cast_us": round(statistics.median(tc_us), 2),
                "torch_cast_over_cand_range": [round(min(tc_spd), 3), round(max(tc_spd), 3)],
                "torch_native_us": round(statistics.median(tn_us), 2),
                "torch_native_over_cand_range": [round(min(tn_spd), 3), round(max(tn_spd), 3)],
                "kernel_us": pmc.get("kernel_us"),
                "vgpr": pmc.get("vgpr"),
                "sgpr": pmc.get("sgpr"),
                "lds_bytes": pmc.get("lds_bytes"),
                "scratch_bytes": pmc.get("scratch_bytes"),
                "l2_read_kb": pmc.get("l2_read_kb"),
                "l2_read_amplification": pmc.get("l2_read_amplification"),
                "l2_hit_pct": pmc.get("l2_hit_pct"),
                "l1_stall_pct": pmc.get("l1_stall_pct"),
                "isa_v_exp_f32": isa.get("v_exp_f32"),
                "isa_scratch_bytes": isa.get("scratch_bytes"),
                "isa_scratch_ops": isa.get("scratch_ops"),
            }
        summary_rows.append(row)

    summary = {
        "experiment": "week5_optional_softmax_register_pressure_ablation",
        "dtype_contract": "FP16 input -> FP32 accumulate/exp -> FP16 output (pure TileLang)",
        "pytorch_references": {
            "torch_cast": "torch.softmax(x.float(), dim=-1).half()  # INCLUDES explicit FP16->FP32->FP16 casts",
            "torch_native": "torch.softmax(x, dim=-1)  # NO external cast (native FP16 call)",
        },
        "aa_calibration": {"max_aa_d": round(max_aa_d, 5), "gate_g": round(gate_g, 4)},
        "correctness": {k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in corr.items()},
        "summary_rows": summary_rows,
    }
    _save_json(out_dir / "softmax_ablation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--repo-root", type=Path, default=Path("/srv/shaowenjie-storage/hlk"))
    ap.add_argument("--worker-correctness", action="store_true")
    ap.add_argument("--worker-time", action="store_true")
    ap.add_argument("--worker-profile", action="store_true")
    ap.add_argument("--mode", default="pair")
    ap.add_argument("--seed", type=int, default=4001)
    ap.add_argument("--strategy", default="local_cache")
    ap.add_argument("--dims", default="512,4096")
    ap.add_argument("--isa-out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker_correctness:
        worker_correctness(args.out_json)
        return 0
    if args.worker_time:
        worker_time_window(args.mode, args.seed, args.out_json)
        return 0
    if args.worker_profile:
        m, n = (int(v) for v in args.dims.split(","))
        worker_profile_one(args.strategy, m, n, args.isa_out)
        return 0
    run_all(args.out, args.repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
