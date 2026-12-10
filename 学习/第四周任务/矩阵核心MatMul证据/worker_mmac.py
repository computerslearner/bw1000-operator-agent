import argparse
import ctypes
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

ROOT = Path("/srv/shaowenjie-storage/hlk")
OUT_ROOT = ROOT / "results/engineering/week4_mmac_matmul"
sys.path.insert(0, str(ROOT))

from runner.device import verify_assigned_device
from runner.profile import TraceControl, trace_calls
from runner.timing import benchmark_weekly_pair

SCALAR_LIB = ctypes.CDLL(str(OUT_ROOT / "scalar_fp16.so"))
SCALAR_LIB.launch_scalar_tiled_fp16.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
SCALAR_LIB.launch_scalar_tiled_fp16.restype = ctypes.c_int

_GFX936_FP16_MMAC = """
#if defined(__gfx936__) && !__has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16) && __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16
#endif
"""

SHAPES = {
    "M1": (128, 128, 128),
    "M2": (512, 512, 512),
    "M3": (1024, 1024, 1024),
    "M4": (2048, 2048, 2048),
    "M5": (512, 4096, 4096),
    "M6": (1000, 1024, 1000),
    "M_PEAK": (4096, 4096, 4096),
}

_KERNEL_CACHE = {}

def build_mmac_kernel(m, k, n, tile_m, tile_n, tile_k, threads, swizzle=False, pipelined=False):
    key = (m, k, n, tile_m, tile_n, tile_k, threads, swizzle, pipelined)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    all_div = (m % tile_m == 0) and (n % tile_n == 0) and (k % tile_k == 0)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]

    if all_div and not swizzle:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
                 C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])
        compiled = tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})
    elif all_div and swizzle:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
                 C: T.Tensor((m, n), "float16")):
            with T.Kernel(n // tile_n, m // tile_m, threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    T.copy(A[bm * tile_m, bk * tile_k], left)
                    T.copy(B[bk * tile_k, bn * tile_n], right)
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])
        compiled = tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})
    elif not swizzle:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
                 C: T.Tensor((m, n), "float16")):
            with T.Kernel(T.ceildiv(n, tile_n), T.ceildiv(m, tile_m), threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    for i, v in T.Parallel(tile_m, tile_k):
                        row = bm * tile_m + i
                        left[i, v] = T.if_then_else(row < m, A[row, bk * tile_k + v], T.Cast("float16", 0))
                    for v, j in T.Parallel(tile_k, tile_n):
                        col = bn * tile_n + j
                        right[v, j] = T.if_then_else(col < n, B[bk * tile_k + v, col], T.Cast("float16", 0))
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    if bm * tile_m + i < m and bn * tile_n + j < n:
                        C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])
        compiled = tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})
    else:
        @T.prim_func
        def gemm(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
                 C: T.Tensor((m, n), "float16")):
            with T.Kernel(T.ceildiv(n, tile_n), T.ceildiv(m, tile_m), threads=threads) as (bn, bm):
                T.import_source(_GFX936_FP16_MMAC)
                left = T.alloc_shared((tile_m, tile_k), "float16")
                right = T.alloc_shared((tile_k, tile_n), "float16")
                acc = T.alloc_fragment((tile_m, tile_n), "float32")
                T.annotate_layout({
                    left: tilelang.layout.make_swizzled_layout(left),
                    right: tilelang.layout.make_swizzled_layout(right),
                })
                T.clear(acc)
                for bk in T.serial(k // tile_k):
                    for i, v in T.Parallel(tile_m, tile_k):
                        row = bm * tile_m + i
                        left[i, v] = T.if_then_else(row < m, A[row, bk * tile_k + v], T.Cast("float16", 0))
                    for v, j in T.Parallel(tile_k, tile_n):
                        col = bn * tile_n + j
                        right[v, j] = T.if_then_else(col < n, B[bk * tile_k + v, col], T.Cast("float16", 0))
                    T.gemm(left, right, acc)
                for i, j in T.Parallel(tile_m, tile_n):
                    if bm * tile_m + i < m and bn * tile_n + j < n:
                        C[bm * tile_m + i, bn * tile_n + j] = T.Cast("float16", acc[i, j])
        compiled = tilelang.compile(gemm, target={"kind": "hcu", "mcpu": arch})

    _KERNEL_CACHE[key] = compiled
    return compiled

def make_inputs(m, k, n, seed=2026):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale = 1.0 / (k ** 0.5)
    a = ((torch.rand((m, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale).to(dtype=torch.float16, device="cuda")
    b = ((torch.rand((k, n), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale).to(dtype=torch.float16, device="cuda")
    return a, b

def make_call(variant, m, k, n, a, b):
    if variant == "scalar_tiled_fp16":
        def call():
            c = torch.empty((m, n), device=a.device, dtype=torch.float16)
            rc = SCALAR_LIB.launch_scalar_tiled_fp16(m, k, n, a.data_ptr(), b.data_ptr(), c.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"HIP error {rc}")
            return c
        return call
    if variant == "mmac_64x64x32":
        kern = build_mmac_kernel(m, k, n, 64, 64, 32, 128, swizzle=False, pipelined=False)
        def call():
            c = torch.empty((m, n), device=a.device, dtype=torch.float16)
            kern(a, b, c)
            return c
        return call
    if variant == "mmac_128x128x32_swz":
        kern = build_mmac_kernel(m, k, n, 128, 128, 32, 256, swizzle=True, pipelined=False)
        def call():
            c = torch.empty((m, n), device=a.device, dtype=torch.float16)
            kern(a, b, c)
            return c
        return call
    if variant == "torch_mm_fp16":
        def call():
            return torch.mm(a, b)
        return call
    raise ValueError(variant)

def probe_us(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / 5.0

def paired_adaptive(fn_a, fn_b, seed=17):
    pa, pb = probe_us(fn_a), probe_us(fn_b)
    slowest = max(pa, pb)
    if slowest < 1000.0:
        res = benchmark_weekly_pair(fn_a, fn_b)
        res["timing_mode"] = "weekly_default"
        res["probe_us"] = {"a": pa, "b": pb}
        return res
    rng = random.Random(seed)
    warmup = 5 if slowest > 10000.0 else 10
    calls_per_group = max(2, min(25, int(40000.0 / slowest)))
    n_events = 10 if slowest > 10000.0 else 20
    rounds, groups = 3, 5
    def measure_arm(fn):
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        gm = []
        for _ in range(groups):
            t0 = time.perf_counter()
            for _ in range(calls_per_group): fn()
            torch.cuda.synchronize()
            gm.append((time.perf_counter() - t0) * 1e6 / calls_per_group)
        ev = []
        for _ in range(n_events):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ev.append(s.elapsed_time(e) * 1000.0)
        return gm, ev
    rw, cw, re_, ce = [], [], [], []
    order = []
    for _ in range(rounds):
        first = rng.choice(["reference", "candidate"])
        seq = [first, "candidate" if first == "reference" else "reference"]
        order.append(seq)
        for nm in seq:
            gw, ew = measure_arm(fn_a if nm == "reference" else fn_b)
            if nm == "reference": rw.extend(gw); re_.extend(ew)
            else: cw.extend(gw); ce.extend(ew)
    def summ(xs):
        xs_s = sorted(xs)
        q = statistics.quantiles(xs_s, n=4, method="inclusive")
        med = statistics.median(xs_s)
        return {"median_us": med, "p90_us": xs_s[min(len(xs_s)-1, int(round(0.9*(len(xs_s)-1))))], "iqr_us": q[2]-q[0], "samples_us": xs}
    rsw, csw = summ(rw), summ(cw)
    rse, cse = summ(re_), summ(ce)
    return {
        "timing_mode": "adaptive_ms",
        "timing_params": {"rounds": rounds, "groups": groups, "calls_per_group": calls_per_group, "events_per_round": n_events, "warmup": warmup},
        "probe_us": {"a": pa, "b": pb},
        "order": order,
        "reference": {"wall_group_mean_us": rsw, "event_us": rse},
        "candidate": {"wall_group_mean_us": csw, "event_us": cse},
        "wall_speedup": rsw["median_us"] / csw["median_us"],
        "event_speedup": rse["median_us"] / cse["median_us"],
    }

def inspect_isa(out_dir: Path):
    info = {}
    # 1. scalar_fp16.s
    s_txt = (OUT_ROOT / "scalar_fp16.s").read_text(errors="ignore")
    def parse_s(txt):
        mmac_lines = [ln.strip() for ln in txt.splitlines() if "v_mmac" in ln or "v_mfma" in ln]
        fma_lines = [ln.strip() for ln in txt.splitlines() if "v_fma_f32" in ln]
        vgpr = re.findall(r"\.vgpr_count:\s*(\d+)", txt)
        sgpr = re.findall(r"\.sgpr_count:\s*(\d+)", txt)
        lds = re.findall(r"\.group_segment_fixed_size:\s*(\d+)", txt)
        return {
            "v_mmac_count": len(mmac_lines),
            "v_mmac_sample": mmac_lines[:6],
            "v_fma_f32_count": len(fma_lines),
            "vgpr_count": int(vgpr[0]) if vgpr else None,
            "sgpr_count": int(sgpr[0]) if sgpr else None,
            "lds_bytes": int(lds[0]) if lds else None,
        }
    info["scalar_tiled_fp16"] = parse_s(s_txt)

    # 2. TileLang mmac kernels on 1024x1024x1024
    for name, cfg in [
        ("mmac_64x64x32", (64, 64, 32, 128, False)),
        ("mmac_128x128x32_swz", (128, 128, 32, 256, True)),
    ]:
        tm, tn, tk, th, swz = cfg
        kern = build_mmac_kernel(1024, 1024, 1024, tm, tn, tk, th, swizzle=swz, pipelined=False)
        src = kern.get_kernel_source()
        (out_dir / f"{name}_1024.hip").write_text(src)
        # Try compiling kernel source or inspecting compiled library/cache via dccobjdump
        res = {"hip_has_mmac_builtin": ("mmac_f32_16x16x16" in src), "hip_source_lines": len(src.splitlines())}
        # Locate tilelang compiled .so / .hsaco from kernel.adapter or libpath
        lib_candidates = []
        for attr in ("libpath", "kernel_path", "so_path"):
            val = getattr(kern, attr, None)
            if val:
                lib_candidates.append(str(val))
        adapter = getattr(kern, "adapter", None)
        if adapter is not None:
            for attr in ("libpath", "kernel_path", "so_path", "lib_path"):
                val = getattr(adapter, attr, None)
                if val:
                    lib_candidates.append(str(val))
            lib_obj = getattr(adapter, "lib", None)
            if lib_obj is not None and getattr(lib_obj, "_name", None):
                lib_candidates.append(str(lib_obj._name))
        res["lib_candidates"] = lib_candidates
        for lp in lib_candidates:
            if lp and Path(lp).exists():
                p = subprocess.run(["/opt/dtk/llvm/bin/dccobjdump", f"--inputs={lp}", "--show-sass"], capture_output=True, text=True, timeout=60)
                if p.returncode == 0 and p.stdout:
                    (out_dir / f"{name}_1024.sass").write_text(p.stdout)
                    mmacs = [ln.strip() for ln in p.stdout.splitlines() if "v_mmac" in ln or "v_mfma" in ln]
                    fmas = [ln.strip() for ln in p.stdout.splitlines() if "v_fma_f32" in ln]
                    res["dccobjdump_ok"] = True
                    res["v_mmac_count"] = len(mmacs)
                    res["v_mmac_sample"] = mmacs[:8]
                    res["v_fma_f32_count"] = len(fmas)
                p2 = subprocess.run(["/opt/dtk/llvm/bin/llvm-readobj", "--notes", lp], capture_output=True, text=True, timeout=30)
                if p2.returncode == 0 and p2.stdout:
                    (out_dir / f"{name}_1024.notes").write_text(p2.stdout)
                    for k_re, field in [(r"\.vgpr_count:\s*(\d+)", "vgpr_count"), (r"\.sgpr_count:\s*(\d+)", "sgpr_count"), (r"\.group_segment_fixed_size:\s*(\d+)", "lds_bytes")]:
                        m_re = re.search(k_re, p2.stdout)
                        if m_re:
                            res[field] = int(m_re.group(1))
                break
        info[name] = res
    (out_dir / "isa_verification.json").write_text(json.dumps(info, indent=2))
    print("ISA_VERIFICATION:", json.dumps(info), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("out_dir")
    ap.add_argument("args", nargs="*")
    ns = ap.parse_args()
    out = Path(ns.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    dev_info = verify_assigned_device()
    (out / "process.json").write_text(json.dumps({"device": dev_info, "pid": os.getpid(), "phase": ns.phase, "torch": torch.__version__, "hip": torch.version.hip}, indent=2))

    with torch.inference_mode():
        if ns.phase == "isa":
            inspect_isa(out)
        elif ns.phase == "gate":
            rows = []
            for sid in ns.args:
                m, k, n = SHAPES[sid]
                a, b = make_inputs(m, k, n)
                exp = torch.mm(a.float(), b.float()).half()
                variants = ["mmac_64x64x32", "mmac_128x128x32_swz", "torch_mm_fp16"] if sid == "M_PEAK" else ["scalar_tiled_fp16", "mmac_64x64x32", "mmac_128x128x32_swz", "torch_mm_fp16"]
                for var in variants:
                    y = make_call(var, m, k, n, a, b)()
                    torch.cuda.synchronize()
                    delta = (y.float() - exp.float()).abs()
                    bad = int(((delta > 5e-3 + 5e-3 * exp.float().abs()) | (~torch.isfinite(y))).sum().item())
                    rows.append({"shape": sid, "dims": [m, k, n], "variant": var, "dtype": str(y.dtype), "bad": bad, "max_abs": float(delta.max().item())})
                    print(f"GATE {sid} {var}: bad={bad} max_abs={delta.max().item():.6f}", flush=True)
            (out / "checks.json").write_text(json.dumps(rows, indent=2))
            if any(r["bad"] > 0 for r in rows):
                sys.exit(2)
        elif ns.phase == "profile":
            sid, var = ns.args[0], ns.args[1]
            m, k, n = SHAPES[sid]
            a, b = make_inputs(m, k, n)
            fn = make_call(var, m, k, n, a, b)
            p_us = probe_us(fn)
            reps = 10 if p_us > 10000.0 else 20
            for _ in range(5): fn()
            torch.cuda.synchronize()
            trace_calls(fn, reps, TraceControl(), f"{sid}_{var}", synchronize=torch.cuda.synchronize)
        elif ns.phase == "pair":
            # args: var_a var_b shape1 shape2 ...
            var_a, var_b = ns.args[0], ns.args[1]
            sids = ns.args[2:]
            for sid in sids:
                m, k, n = SHAPES[sid]
                a, b = make_inputs(m, k, n)
                fn_a = make_call(var_a, m, k, n, a, b)
                fn_b = make_call(var_b, m, k, n, a, b)
                res = paired_adaptive(fn_a, fn_b, seed=17)
                res["shape"] = sid; res["dims"] = [m, k, n]; res["var_a"] = var_a; res["var_b"] = var_b
                (out / f"{sid}.json").write_text(json.dumps(res, indent=2))
                print(f"PAIR {var_a} vs {var_b} {sid}: a={res['reference']['wall_group_mean_us']['median_us']:.2f}us b={res['candidate']['wall_group_mean_us']['median_us']:.2f}us spd={res['wall_speedup']:.3f}x", flush=True)

if __name__ == "__main__":
    main()
