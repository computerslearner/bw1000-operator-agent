import argparse
import ctypes
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/srv/shaowenjie-storage/hlk")
W3_ROOT = ROOT / "results/engineering/week3_eight_ops/20261201-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(W3_ROOT))

from runner.device import verify_assigned_device
from runner.profile import TraceControl, trace_calls
from runner.timing import benchmark_weekly_pair
import reference

LIB = ctypes.CDLL(str(W3_ROOT / "operators.so"))
LIB.launch.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
LIB.launch.restype = ctypes.c_int

TOL = {
    "OP01": (1e-6, 1e-6),
    "OP02": (1e-4, 1e-4),
    "OP02_W3": (1e-4, 1e-4),
    "OP03": (1e-5, 1e-5),
    "OP04": (1e-5, 1e-5),
    "OP05": (1e-5, 1e-5),
    "OP06": (1e-4, 1e-4),
    "OP07": (1e-3, 1e-3),
    "OP08": (1e-3, 1e-3),
}

SHAPES = {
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

_OP02_CACHE = {}

def load_op02_builder():
    spec = importlib.util.spec_from_file_location("op02_mod", str(ROOT / "kernels/hcu/reduce_sum_fp32.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build

def get_op02_kernel(m, n, block, threads):
    key = (m, n, block, threads)
    if key not in _OP02_CACHE:
        builder = load_op02_builder()
        _OP02_CACHE[key] = builder(m, n, block=block, threads=threads)
    return _OP02_CACHE[key]

def make_inputs(op_key, dims, seed=2026):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    def rand_t(shape, dtype, scale=1.0):
        t = (torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale
        return t.to(dtype=dtype, device="cuda")
    if op_key == "OP01":
        return (rand_t(dims, torch.float32), rand_t(dims, torch.float32))
    if op_key in ("OP02", "OP02_W3", "OP03"):
        return (rand_t(dims, torch.float32),)
    if op_key == "OP04":
        return (rand_t(dims, torch.float32), rand_t((dims[-1],), torch.float32))
    if op_key == "OP05":
        return (rand_t(dims, torch.float32), rand_t((dims[-1],), torch.float32), rand_t((dims[-1],), torch.float32))
    if op_key == "OP06":
        m, k, n = dims
        s = (1.0 / (k ** 0.5))
        return (rand_t((m, k), torch.float32, s), rand_t((k, n), torch.float32, s))
    if op_key == "OP07":
        m, k, n = dims
        s = (1.0 / (k ** 0.5))
        return (rand_t((m, k), torch.float16, s), rand_t((k, n), torch.float16, s), rand_t((n,), torch.float16, 0.25))
    if op_key == "OP08":
        return (rand_t(dims, torch.float16), rand_t(dims, torch.float16), rand_t((dims[-1],), torch.float16))
    raise ValueError(op_key)

def run_ref(op_key, vals):
    if op_key == "OP01": return torch.relu(vals[0] + vals[1])
    if op_key in ("OP02", "OP02_W3"): return vals[0].sum(dim=-1, keepdim=True)
    if op_key == "OP03": return reference.ref_softmax_f32(*vals)
    if op_key == "OP04": return reference.ref_rmsnorm_f32(*vals)
    if op_key == "OP05": return reference.ref_layer_norm(*vals)
    if op_key == "OP06": return reference.ref_matmul_f32(*vals)
    if op_key == "OP07": return reference.ref_matmul_bias_silu(*vals)
    if op_key == "OP08": return reference.ref_residual_rms_norm(*vals)
    raise ValueError(op_key)

def make_call(op_key, mode, vals):
    if op_key in ("OP02", "OP02_W3"):
        x = vals[0]
        m, n = x.shape
        if mode == 0:
            block, threads = 256, 128
        elif op_key == "OP02":
            block, threads = 1024, 1024
        else:
            block, threads = 128, 128
        kern = get_op02_kernel(m, n, block, threads)
        def call():
            out = torch.empty((m, 1), device=x.device, dtype=torch.float32)
            kern(x, out)
            return out
        return call

    op_num = int(op_key[2:])
    a = vals[0]
    if op_num in (6, 7):
        m, k = a.shape
        n = vals[1].shape[1]
        shape = (m, n)
    else:
        shape = a.shape
        n = shape[-1]
        m = a.numel() // n
        k = 0
    def call():
        out = torch.empty(shape, device=a.device, dtype=a.dtype)
        temp = torch.empty_like(out) if op_num in (1, 7) and mode == 0 else None
        temp2 = torch.empty_like(out) if op_num == 7 and mode == 0 else None
        first = torch.mm(a.float(), vals[1].float()) if op_num == 7 else a
        args = (first, *vals[1:])
        ptrs = [v.data_ptr() for v in args] + [None] * (3 - len(args))
        rc = LIB.launch(
            op_num, mode, m, k, n, *ptrs,
            out.data_ptr(),
            temp.data_ptr() if temp is not None else None,
            temp2.data_ptr() if temp2 is not None else None,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"HIP launch error {rc}")
        return out
    return call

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

    # Millisecond-scale adaptive paired protocol (same alternating 3-round x 5-group + event design)
    import random
    rng = random.Random(seed)
    warmup = 5 if slowest > 10000.0 else 10
    calls_per_group = max(2, min(25, int(40000.0 / slowest)))
    n_events = 10 if slowest > 10000.0 else 20
    rounds = 3
    groups = 5

    def measure_arm(fn):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g_means = []
        for _ in range(groups):
            t0 = time.perf_counter()
            for _ in range(calls_per_group):
                fn()
            torch.cuda.synchronize()
            g_means.append((time.perf_counter() - t0) * 1e6 / calls_per_group)
        ev_ms = []
        for _ in range(n_events):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ev_ms.append(s.elapsed_time(e) * 1000.0)
        return g_means, ev_ms

    ref_w, cand_w, ref_e, cand_e = [], [], [], []
    order = []
    for _ in range(rounds):
        first = rng.choice(["reference", "candidate"])
        seq = [first, "candidate" if first == "reference" else "reference"]
        order.append(seq)
        for name in seq:
            gw, ew = measure_arm(fn_a if name == "reference" else fn_b)
            if name == "reference":
                ref_w.extend(gw); ref_e.extend(ew)
            else:
                cand_w.extend(gw); cand_e.extend(ew)

    def summarize(xs):
        xs_s = sorted(xs)
        q = statistics.quantiles(xs_s, n=4, method="inclusive")
        p90_idx = min(len(xs_s) - 1, int(round(0.9 * (len(xs_s) - 1))))
        med = statistics.median(xs_s)
        return {
            "median_us": med,
            "p90_us": xs_s[p90_idx],
            "iqr_us": q[2] - q[0],
            "relative_iqr": (q[2] - q[0]) / med if med > 0 else 0.0,
            "samples_us": xs,
        }

    rs_w, cs_w = summarize(ref_w), summarize(cand_w)
    rs_e, cs_e = summarize(ref_e), summarize(cand_e)
    return {
        "timing_mode": "adaptive_ms",
        "timing_params": {"rounds": rounds, "groups": groups, "calls_per_group": calls_per_group, "events_per_round": n_events, "warmup": warmup, "seed": seed},
        "probe_us": {"a": pa, "b": pb},
        "order": order,
        "reference": {"wall_group_mean_us": rs_w, "event_us": rs_e},
        "candidate": {"wall_group_mean_us": cs_w, "event_us": cs_e},
        "wall_speedup": rs_w["median_us"] / cs_w["median_us"],
        "event_speedup": rs_e["median_us"] / cs_e["median_us"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op_key")
    ap.add_argument("phase")
    ap.add_argument("out_dir")
    ap.add_argument("shapes", nargs="*")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    dev_info = verify_assigned_device()
    (out / "process.json").write_text(json.dumps({
        "device": dev_info, "pid": os.getpid(), "op_key": args.op_key, "phase": args.phase,
        "torch": torch.__version__, "hip": torch.version.hip,
    }, indent=2))

    shape_map = dict(SHAPES[args.op_key])
    sel = args.shapes if args.shapes else list(shape_map.keys())
    atol, rtol = TOL[args.op_key]

    with torch.inference_mode():
        if args.phase == "gate":
            rows = []
            for sid in sel:
                dims = shape_map[sid]
                vals = make_inputs(args.op_key, dims)
                exp = run_ref(args.op_key, vals)
                for mode in (0, 1):
                    y = make_call(args.op_key, mode, vals)()
                    torch.cuda.synchronize()
                    delta = (y.float() - exp.float()).abs()
                    bad = int(((delta > atol + rtol * exp.float().abs()) | (~torch.isfinite(y))).sum().item())
                    rows.append({
                        "op_key": args.op_key, "shape": sid, "dims": list(dims), "mode": mode,
                        "dtype": str(y.dtype), "bad": bad, "max_abs": float(delta.max().item()),
                    })
            (out / "checks.json").write_text(json.dumps(rows, indent=2))
            bad_any = [r for r in rows if r["bad"] > 0]
            print(f"GATE {args.op_key}: {len(rows)} checks, fails={len(bad_any)}", flush=True)
            if bad_any:
                print(json.dumps(bad_any), flush=True)
                sys.exit(2)
        elif args.phase.startswith("profile"):
            mode = int(args.phase[-1])
            sid = sel[0]
            dims = shape_map[sid]
            vals = make_inputs(args.op_key, dims)
            fn = make_call(args.op_key, mode, vals)
            p_us = probe_us(fn)
            reps = 10 if p_us > 10000.0 else 20
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            trace_calls(fn, reps, TraceControl(), f"{args.op_key}_{sid}_m{mode}", synchronize=torch.cuda.synchronize)
        else:
            for sid in sel:
                dims = shape_map[sid]
                vals = make_inputs(args.op_key, dims)
                fn_a = make_call(args.op_key, 0, vals)
                fn_b = make_call(args.op_key, 0 if args.phase == "aa" else 1, vals)
                res = paired_adaptive(fn_a, fn_b, seed=17)
                res["op_key"] = args.op_key
                res["shape"] = sid
                res["dims"] = list(dims)
                (out / f"{sid}.json").write_text(json.dumps(res, indent=2))
                print(f"BENCH {args.op_key} {args.phase} {sid} {dims}: ref={res['reference']['wall_group_mean_us']['median_us']:.2f}us cand={res['candidate']['wall_group_mean_us']['median_us']:.2f}us spd={res['wall_speedup']:.3f}x mode={res['timing_mode']}", flush=True)

if __name__ == "__main__":
    main()
