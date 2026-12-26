"""Build a single executable module from legal per-geometry schedules and a model G0."""
import ast
import difflib
from math import prod

from optimization import matrix_mmac
from optimization.candidates import encode_unified_diff
from optimization.reduce_width import MASKED

MATRIX = {"matmul_v1", "matmul_bias_silu_v1"}
POINT = {"add_relu_fp16_v1", "silu_fp16_dev_v1", "swiglu_fp16_v1"}
NORM = {"layernorm_compat_v1", "rmsnorm_v1", "residual_rmsnorm_v1"}


def actions(task, dims):
    """Return a legal menu in fixed-control order. The model sees it sorted by name."""
    if task in MATRIX:
        m, n, k = dims
        preferred = matrix_mmac.tiles(m, n, k)
        if not preferred:
            return {}
        tiles = [preferred, (64, 64, 32), (128, 128, 32), (64, 64, 64),
                 (64, 128, 32), (128, 64, 32), (64, 64, 16)]
        return {"mm" + "x".join(map(str, v)): v for v in tiles
                if all(d % t == 0 for d, t in zip(dims, v))}
    if task in POINT:
        # Work per thread and number of waves are independent choices.
        pairs = [(128, 8), (256, 4), (256, 8), (64, 4), (64, 8), (128, 4), (256, 2), (512, 4)]
        if prod(dims) < 80*512:
            pairs = [(64, 2), (128, 1), (64, 4), *pairs]
        return {f"t{t}v{v}": (t*v, t) for t, v in pairs}
    m, n = dims
    if task == "reduce_sum_v1":
        groups = [(4, 64), (2, 128), (1, 64), (2, 64), (1, 256), (4, 128)]
        if n >= 4096:
            groups = [(1, 256), (1, 512), (1, 64), (2, 128), (2, 256), (4, 128)]
        return {f"r{r}t{t}": (r, t, 1024 if n >= 4096 else 256) for r, t in groups}
    threads = [256, 512, 128, 1024, 64] if n >= 2048 else [128, 64, 256, 512, 1024]
    if task in NORM or task == "softmax_v1":
        return {f"row{t}": (256, t) for t in threads
                if (n <= 64*t and t <= max(512, n)
                    and not (task == "softmax_v1" and t == 128))}
    raise ValueError("unregistered schedule family")


def resident(task):
    """One row per block, preserve centered variance and the residual FP16 round."""
    layer = task == "layernorm_compat_v1"
    residual = task == "residual_rmsnorm_v1"
    extra = 'R: T.Tensor((M,N),"float16"), ' if residual else ""
    beta = 'B: T.Tensor((N,),"float16"), ' if layer else ""
    read = 'T.Cast("float32", X[row,j])'
    if residual:
        read = f'T.Cast("float32", T.Cast("float16", {read} + T.Cast("float32", R[row,j])))'
    center = """
            mean = T.alloc_fragment((1,), "float32")
            T.reduce_sum(data, mean, dim=0, clear=True)
            for j in T.Parallel(width):
                if j < N:
                    data[j] = data[j] - mean[0] / T.float32(N)
""" if layer else ""
    shift = ' + T.Cast("float32", B[j])' if layer else ""
    return f'''
def _resident(M, N, threads):
    width = ((N + threads - 1) // threads) * threads
    @T.prim_func
    def resident(X: T.Tensor((M,N),"float16"), {extra}G: T.Tensor((N,),"float16"),
                 {beta}Y: T.Tensor((M,N),"float16")):
        with T.Kernel(M, threads=threads) as row:
            data = T.alloc_fragment((width,), "float32")
            sq = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(width):
                if j < N:
                    data[j] = {read}
                else:
                    data[j] = T.float32(0)
{center}
            for j in T.Parallel(width):
                sq[j] = data[j] * data[j]
            T.reduce_sum(sq, total, dim=0, clear=True)
            scale = T.rsqrt(total[0] / T.float32(N) + T.float32(1e-5))
            for j in T.Parallel(width):
                if j < N:
                    y = data[j] * scale * T.Cast("float32", G[j]){shift}
                    Y[row,j] = T.Cast("float16", y)
    return resident
'''


def specialize(source, task, routes):
    if not routes or any(name not in actions(task, dims) for dims, name in routes.items()):
        raise ValueError("illegal or empty schedule")
    config = {dims: actions(task, dims)[name] for dims, name in sorted(routes.items())}
    if task in MATRIX:
        return matrix_mmac.specialize(source, task, routes=config)
    build, = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
              and node.name == "build"]
    if build.decorator_list or "_base_build" in source or "def build(" not in source:
        raise ValueError("unsupported build entry")
    helper = ""
    if task in NORM:
        helper = resident(task)
        call = 'tilelang.compile(_resident(*dims, cfg[1]), target={"kind":"hcu","mcpu":"gfx936"})'
    elif task == "reduce_sum_v1":
        helper = MASKED.replace("_masked(M, N, rows, lanes)", "_masked(M, N, rows, lanes, tile_width)")
        helper = helper.replace("255", "(tile_width - 1)").replace("256", "tile_width")
        call = 'tilelang.compile(_masked(*dims, *cfg), target={"kind":"hcu","mcpu":"gfx936"})'
    else:
        call = "_base_build(*dims, block=cfg[0], threads=cfg[1])"
    return source.replace("def build(", "def _base_build(", 1).rstrip() + "\n" + helper + f'''
def build(*dims, block=256, threads=128):
    cfg = {config!r}.get(dims)
    if cfg is None:
        return _base_build(*dims, block=block, threads=threads)
    return {call}
'''


def materialize(store, parent, task, routes, shape_spec):
    if not routes:
        return parent
    entry = parent.manifest["entry"]
    source = parent.files[entry].decode()
    child = specialize(source, task, routes)
    ast.parse(child)
    diff = difflib.unified_diff(source.splitlines(True), child.splitlines(True),
                                fromfile="a/"+entry, tofile="b/"+entry)
    return store.apply(task, parent.id, encode_unified_diff(diff), shape_spec=shape_spec)
