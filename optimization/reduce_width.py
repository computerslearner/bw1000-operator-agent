"""Development-only Wave64 width policies. All routing happens before compilation."""
import difflib
import hashlib
import inspect
from statistics import median

from optimization.candidates import encode_unified_diff
from optimization.reduce_program import emit
from optimization.reduce_schedule import wave_sum
from optimization.reduce_variants import wrap_compile

# Synthetic contiguous FP16 stress cases. Frequencies in production are unknown.
# The long regression is deliberately on the development side.
PANELS = {
    "dev": [(3072, 256), (3584, 1024), (960, 4095), (768, 6144), (512, 12288), (4096, 8192)],
    "transfer": [(13, 128), (1536, 512), (769, 1003), (896, 2048), (640, 4096), (320, 16384)],
    "holdout": [(23, 12288), (2496, 768), (1728, 1536), (641, 8191), (832, 6144), (576, 10240)],
}
FAMILIES = ("group", "wave", "guard")
BUCKETS = ("short", "tail", "wide", "long")
# Rows per block and threads per row for masked and short rows.
GROUPS = {"group": (2, 128), "wave": (4, 64), "guard": (2, 64)}
WIDE = {"group": "fold", "wave": "dual", "guard": "compensated"}


def geometry(panel):
    return {f"{m}x{n}": dict(key=f"{m}x{n}", shape=[m, n],
                             io=[[[m, n], "float16"], [[m, 1], "float32"]])
            for m, n in PANELS[panel]}


def _width_class(m, n, cu):
    # Keep at least one block per CU after grouping, and bound the tested ABI.
    if m < 4 * cu or m > 4096 or n < 128 or n > 16384:
        return "fallback"
    if n <= 2048 and n % 256 == 0:
        return "short"
    if n % 2048:
        # The masked family was validated up to 16 iterations. Extending to
        # 32 lost more than half the throughput on the first long-tail panel.
        return "tail" if (n + 255) // 256 <= 16 else "fallback"
    if n < 8192:
        return "wide"
    return "long"


def predict(shape, policy, cu):
    m, n = shape
    bucket = _width_class(m, n, cu)
    family = policy.get(bucket, "g0")
    info = dict(bucket=bucket, family=family, rows=m, columns=n, rows_per_cu=m/cu,
                aligned_8=n % 8 == 0, logical_bytes=2*m*n + 4*m)
    if family == "g0":
        return dict(info, mechanism="fallback")
    if bucket in ("short", "tail"):
        rows, lanes = GROUPS[family]
        return dict(info, mechanism="masked", symbol="masked_kernel", grid=(m+rows-1)//rows,
                    block=rows*lanes, rows_per_block=rows, tile=256, rounds=(n+255)//256,
                    elements_per_thread_per_tile=256//lanes, masked_columns=(-n) % 256)
    mode = WIDE[family]
    dual = mode == "dual"
    return dict(info, mechanism=mode, symbol="paired_kernel" if dual else "folded_kernel",
                grid=m, block=256 if dual else 64, rows_per_block=1, tile=1024 if dual else 2048,
                rounds=n//(1024 if dual else 2048), elements_per_thread_per_tile=4 if dual else 32,
                vector_width=2 if dual else 8)


MASKED = """
def _masked(M, N, rows, lanes):
    @T.prim_func
    def masked(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel((M + rows - 1) // rows, threads=rows * lanes) as bx:
            partial = T.alloc_fragment((rows, 256), "float32")
            total = T.alloc_fragment((rows,), "float32")
            T.clear(partial)
            for tile in T.serial((N + 255) // 256):
                for r, j in T.Parallel(rows, 256):
                    if bx * rows + r < M and tile * 256 + j < N:
                        partial[r, j] += T.Cast("float32", x[bx * rows + r, tile * 256 + j])
            T.reduce_sum(partial, total, dim=1, clear=True)
            for r in T.Parallel(rows):
                if bx * rows + r < M:
                    y[bx * rows + r, 0] = total[r]
    return masked

"""


def folded(compensate):
    # Two logical 128-lane halves on one wave. Pairwise leaves shorten the
    # dependency chain, TwoSum carries inter-lane residuals only.
    expr = "(acc[j] + a) + b" if not compensate else "acc[j] + (a + b)"
    name = "_compensated" if compensate else "_fold"
    return f"""
def {name}(M, N):
    @T.prim_func
    def folded(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=64) as row:
            tx = T.get_thread_binding()
            acc = T.alloc_local((8,), "float32")
            part = T.alloc_local((2,), "float32")
            val = T.alloc_local((1,), "float32")
            T.clear(part)
            for side in T.unroll(2):
                T.clear(acc)
                for pair in T.unroll(N // 2048):
                    for j in T.vectorized(8):
                        base = pair * 2048 + tx * 8 + side * 512
                        a = T.Cast("float32", x[row, base + j])
                        b = T.Cast("float32", x[row, base + 1024 + j])
                        acc[j] = {expr}
                for k in T.unroll(8):
                    part[side] += acc[k]
            val[0] = part[0] + part[1]
{wave_sum(compensate)}
            if tx == 0:
                y[row, 0] = val[0]
    return folded

"""


def specialize(source, policy, cu):
    if (set(policy) != set(BUCKETS) or not set(policy.values()) <= {*FAMILIES, "g0"}
            or type(cu) is not int or cu <= 0):
        raise ValueError("invalid width policy")
    helpers = {"masked": MASKED, "fold": folded(False), "compensated": folded(True),
               "dual": emit("dual_v2_t256")}
    router = f"""
def _reduce_route(original, dims, block, threads):
    M, N = dims
    if block != 256 or threads != 128:
        return original
    bucket = _width_class(M, N, {cu})
"""
    used = {}
    for bucket in BUCKETS:
        family = policy[bucket]
        if family == "g0":
            continue
        if bucket in ("short", "tail"):
            mode = "masked"
            rows, lanes = GROUPS[family]
            call = f"_masked(M, N, {rows}, {lanes})"
        else:
            mode = WIDE[family]
            helper = "_program_dual_v2_t256" if mode == "dual" else "_" + mode
            call = f"{helper}(M, N)"
        used[mode] = helpers[mode]
        router += f'    if bucket == "{bucket}":\n        return {call}\n'
    body = inspect.getsource(_width_class) + "".join(used.values())
    return wrap_compile(source, body, router + "    return original\n\n")


def materialize(store, baseline, policy, cu):
    parent = store.load(baseline["source_candidate_id"])
    entry = parent.manifest["entry"]
    raw = parent.files[entry]
    if len(parent.files) != 1 or hashlib.sha256(raw).hexdigest() != baseline["source_hash"]:
        raise ValueError("unverified ReduceSum source")
    source = raw.decode()
    revised = specialize(source, policy, cu)
    diff = difflib.unified_diff(source.splitlines(True), revised.splitlines(True),
                                fromfile="a/"+entry, tofile="b/"+entry)
    return store.apply("reduce_sum_v1", parent.id, encode_unified_diff(diff),
                       shape_spec=baseline["shape_spec"])


def audit(original, actual, cases, policy, cu):
    if set(original) != set(cases) or set(actual) != set(cases):
        raise ValueError("missing shapes")
    routes = {}
    for key, spec in cases.items():
        row = actual[key]
        route = predict(spec["shape"], policy, cu)
        for case in (original[key], row):
            if any(case[k] != v for k, v in spec.items()) or case["graph"]["workspace"]:
                raise ValueError("changed geometry or workspace")
        call, = row["graph"]["calls"]
        if route["mechanism"] == "fallback":
            if original[key] != row:
                raise ValueError("fallback graph changed")
        elif (row["graph"]["binaries"] == original[key]["graph"]["binaries"]
              or call["symbol"] != route["symbol"] or call["args"] != [0, 1]
              or call["grid"] != [route["grid"], 1, 1] or call["block"] != [route["block"], 1, 1]):
            raise ValueError("width route missed: " + key)
        routes[key] = dict(route, launch=call)
    return routes


def select(observations, cu):
    """Fit only on development strata. Numerical rescue never earns speed credit."""
    policy, reasons = {}, {}
    for bucket in BUCKETS:
        keys = [k for k, spec in geometry("dev").items() if _width_class(*spec["shape"], cu) == bucket]
        options = []
        for family in FAMILIES:
            if family not in observations or not keys:
                continue
            rows = [observations[family][k] for k in keys]
            if any(r["status"] not in ("gain", "flat", "invalid_g0") for r in rows):
                continue
            repair = any(r["status"] == "invalid_g0" for r in rows)
            if repair and family != "guard":
                continue
            if not repair and not any(r["status"] == "gain" for r in rows):
                continue
            score = min((median(r["speedups"]) for r in rows if "speedups" in r), default=1.)
            options.append((score, family, repair))
        policy[bucket] = "g0"
        reasons[bucket] = dict(dev=keys, reason="no_stable_gain_or_qualified_repair")
        if options:
            score, family, repair = max(options, key=lambda x: x[0])
            policy[bucket] = family
            reasons[bucket].update(reason="numerical_rescue" if repair else "max_min_median",
                                   eligible_min_median=score if not repair else None)
    return policy, reasons


def worker():
    """Each invocation is a separate scoring process with device packages only."""
    import json
    from pathlib import Path
    import torch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph, prepare_launch, prepared_launch_binding
    from runner.observation import digest
    from runner.process import save
    from runner.timing import benchmark_weekly_pair

    torch.set_num_threads(1)
    device = verify_assigned_device()
    spec = json.loads(Path("/request.json").read_bytes())
    paths = {name: Path("/"+name+".json") for name in spec["packages"]}
    packages = {k: json.loads(path.read_bytes())["cases"] for k, path in paths.items()}
    records = {}
    for key, names in spec["targets"].items():
        m, n = packages["g0"][key]["shape"]
        source = (torch.rand((m, n), generator=torch.Generator().manual_seed(60712)) * 2 - 1).half()
        reference = source.sum(-1, keepdim=True, dtype=torch.float32)
        x = source.cuda()

        def prepare(name):
            if name == "torch":
                return lambda: torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)
            row = packages[name][key]
            graph = LaunchGraph(row["graph"], row["io"])
            op = prepare_launch(graph)
            if op is graph:
                raise ValueError("unexpected generic launcher")

            def call():
                y = torch.empty((m, 1), device=x.device, dtype=torch.float32)
                op(x, y)
                return y
            return call

        calls = {name: prepare(name) for name in names}
        checks = {}
        for name, call in calls.items():
            actual = call().cpu()
            if not torch.equal(x.cpu(), source):
                raise ValueError("input changed")
            checks[name] = bool(torch.allclose(actual, reference, rtol=1e-6, atol=1e-5))
        times = {}
        for label, (left, right) in spec["pairs"].get(key, {}).items():
            if not checks[left] or not checks[right]:
                raise ValueError("pair failed timing-input check")
            times[label] = benchmark_weekly_pair(calls[left], calls[right])
        records[key] = dict(checks=checks, timing=times,
                            input_sha256=hashlib.sha256(source.numpy().tobytes()).hexdigest())
    save(Path("/out/result.json"), dict(device=device, launch=prepared_launch_binding(),
         packages={k: digest(v) for k, v in paths.items()}, records=records))


if __name__ == "__main__":
    worker()
