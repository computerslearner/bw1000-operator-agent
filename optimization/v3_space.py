"""Typed V3 implementation space. Model strings are never executed."""

import hashlib
import os

from optimization.shape_registry import load_shape_spec
from runner.contract import ROOT

PANEL = os.environ.get("HLK_V3_PANEL", "dev")
SPEC = (
    ROOT / "configs" / {"dev": "thesis_dev_v2_shapes.json", "transfer": "v3_transfer_shapes.json"}[PANEL]
)
OPS = dict(
    add_relu_fp16_v1="add_relu",
    silu_fp16_dev_v1="silu",
    swiglu_fp16_v1="swiglu",
    reduce_sum_v1="reduce_sum",
    softmax_v1="softmax",
    rmsnorm_v1="rmsnorm",
    layernorm_compat_v1="layernorm",
    residual_rmsnorm_v1="residual_rmsnorm",
    matmul_v1="matmul",
    matmul_bias_silu_v1="matmul_bias_silu",
)
FOCUS = {
    "layernorm_compat_v1": ("M02", "L02"),
    "reduce_sum_v1": ("M02", "L01"),
    "matmul_v1": ("M01", "M02"),
}
ROWS = {t["task_key"]: {s["shape_id"]: s for s in t["shapes"]} for t in load_shape_spec(SPEC)["tasks"]}
assert set(ROWS) == set(OPS)
MEANING = dict(
    linear="linear tile",
    row="one full row fragment",
    tiled="stream columns into partial sums",
    grouped="four rows in one block",
    centered="keep centered values for output",
    reread="reload input for parallel affine output",
    scalar="16x16 scalar multiply-add",
    mmac="matrix instructions with register tiles",
    halfmm="FP16 MMAC inputs with FP32 accumulation and original two FP16 rounding points",
    retain="retain rounded residual",
    recompute="recompute rounded residual",
    writeback="materialize intermediate",
    inline="inline exponential at output",
    cached="retain exponential for output",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def options(task, sid):
    """Each name identifies an actual algorithm, threads, and tile where applicable."""
    dims = ROWS[task][sid]["values"]
    op = OPS[task]
    if op.startswith("matmul"):
        m, n, k = dims
        scalar = ["scalar_128", "scalar_256", "scalar_64"]
        if min(m, n, k) < 64 or m * n <= 4096:
            return scalar
        tiles = [(64, 64, 32), (64, 128, 32), (128, 64, 32), (128, 128, 32), (64, 64, 16), (128, 128, 16)]
        matrix = ["mmac_%d_%d_%d" % x for x in tiles if x[0] <= m and x[1] <= n]
        if PANEL == "transfer" and op == "matmul_bias_silu":
            matrix += [p.replace("mmac", "halfmm") for p in matrix if p.endswith("_32")]
        return matrix + scalar
    if op in ("add_relu", "silu", "swiglu"):
        return [
            f"linear_{t}_{b}" for t, b in [(128, 256), (64, 128), (256, 512), (128, 512), (256, 1024)]
        ]
    threads = [128, 64, 256] if dims[-1] <= 4096 else [128, 256]
    if op == "reduce_sum":
        return (
            ["tiled_128_256", "tiled_64_256", "tiled_256_512", "tiled_128_512"]
            + [f"row_{t}" for t in threads]
            + (["grouped_512_256"] if dims[0] % 4 == 0 else [])
        )
    modes = {
        "layernorm": ["centered", "reread"],
        "rmsnorm": ["row"],
        "softmax": ["cached", "inline"],
        "residual_rmsnorm": ["retain", "recompute", "writeback"],
    }[op]
    return [f"{mode}_{t}" for mode in modes for t in threads]


def family(plan):
    return plan.split("_")[0]


def geometry(task, sid, plan):
    if plan not in options(task, sid):
        raise ValueError("illegal shape or plan")
    m, *rest = ROWS[task][sid]["values"]
    f, *numbers = plan.split("_")
    n = rest[0] if rest else m

    def div(x, y):
        return (x + y - 1) // y

    threads = int(numbers[0])
    if f in ("mmac", "halfmm"):
        bm, bn, bk = map(int, numbers)
        return dict(
            grid=[div(n, bn), div(m, bm)],
            threads=256,
            tile=[bm, bn, bk],
            outputs_per_thread=bm * bn / 256,
        )
    if f == "scalar":
        return dict(
            grid=[div(m, 16), div(n, 16)],
            threads=threads,
            tile=[16, 16, 16],
            outputs_per_thread=256 / threads,
        )
    block = int(numbers[1]) if len(numbers) > 1 else max(threads, 1 << (n - 1).bit_length())
    if f == "linear":
        grid = [div(n, block)] + ([m] if rest else [])
    else:
        grid = [m // 4 if f == "grouped" else m]
    return dict(
        grid=grid,
        threads=threads,
        tile=block,
        nominal_elements_per_thread=block * (4 if f == "grouped" else 1) / threads,
    )


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("template drift: " + old)
    return text.replace(old, new)


def source(task, sid, plan):
    """Emit a standalone shape-guarded TileLang module from checked source templates."""
    layout = geometry(task, sid, plan)
    dims = tuple(ROWS[task][sid]["values"])
    f = family(plan)
    op = OPS[task]
    text = (ROOT / "kernels/hcu" / (op + "_fp16.py")).read_text(encoding="utf8")
    block = layout["tile"] if f in ("linear", "tiled", "grouped") else 256
    args = f"block={block}, threads={layout['threads']}"
    function = "_impl"
    if op.startswith("matmul"):
        if f == "halfmm":
            # Replace only the operand path. Preserve FP32 accumulators and both epilogues.
            for old, new in [
                (
                    "__builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32",
                    "__builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16",
                ),
                ('a = T.alloc_fragment((bm,bk),"float32")', 'a = T.alloc_fragment((bm,bk),"float16")'),
                ('b = T.alloc_fragment((bk,bn),"float32")', 'b = T.alloc_fragment((bk,bn),"float16")'),
            ]:
                if text.count(old) != 2:
                    raise ValueError("unexpected fused template")
                text = text.replace(old, new)
            for operand in ("A", "B"):
                (line,) = [
                    x
                    for x in text.splitlines()
                    if "T.if_then_else" in x and f'T.Cast("float32", {operand}[' in x
                ]
                text = replace(text, line, line.replace('"float32"', '"float16"'))
        if f == "scalar":
            function = "_scalar_parent"
        else:
            tile = tuple(layout["tile"])
            exact = all(x % y == 0 for x, y in zip(dims, tile))
            text = replace(text, "tile = _mmac_tiles(m,n,k)", f"tile = {tile if exact else None}")
            if not exact:
                text = replace(text, "tail = _mmac_tail_tiles(m,n,k)", f"tail = {tile}")
        # No optional library is permitted in this experiment.
        text = text.replace("library = _rocblas_build(m, n, k)", "library = None")
        text = text.replace("fused = _fused_rocblas_build(m, n, k)", "fused = None")
    elif op == "layernorm" and f == "reread":
        text = replace(
            text, "norm = centered[i] *", 'norm = (T.Cast("float32", X[row, i]) - total[0] / n) *'
        )
    elif op == "residual_rmsnorm":
        text = replace(text, 'STRATEGY = "retain"', f'STRATEGY = "{f}"')
    elif op == "softmax":
        text = replace(
            text,
            "effective_threads = 64 if (m, n) == (1, 128) else threads",
            "effective_threads = threads",
        )
        if f == "inline":
            text = replace(
                text, "exponentials[i] / denominator[0]", "T.exp(values[i] - maximum[0]) / denominator[0]"
            )
    elif op == "reduce_sum":
        start = text.index("    # Use the wave64")
        end = text.index("    @T.prim_func", start)
        text = text[:start] + text[end:]
        if f == "row":
            args = f"block={layout['tile']}, threads={layout['threads']}"
        if f == "grouped":
            text = (
                text[:start]
                + '    return tilelang.compile(_grouped_narrow(m,n), target={"kind":"hcu","mcpu":"gfx936"})\n'
            )
    text = replace(text, "def build(", "def _impl(")
    # Explicitly cut off all ctypes dispatch even if the caller has a library bound.
    text = text.replace('os.environ.get("HLK_', '_empty.get("HLK_')
    text += "\n_empty = {}\n"
    text += f'\ndef build(*axes, block=256, threads=128):\n    if axes != {dims!r}:\n        raise ValueError("shape not covered")\n    return {function}(*axes, {args})\n'
    compile(text, plan, "exec")
    return text


def menu(task, sid):
    return {p: MEANING[family(p)] for p in options(task, sid)}


def identity():
    paths = [SPEC] + [ROOT / "kernels/hcu" / (op + "_fp16.py") for op in OPS.values()]
    paths += [
        ROOT / "tasks" / t / name
        for t in OPS
        for name in ("reference.py", "eval_config.json", "tolerance_record.json")
    ]
    return {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in paths}
