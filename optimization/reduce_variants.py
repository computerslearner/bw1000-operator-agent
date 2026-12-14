"""Exact-parent transforms for the audited v2 FP32 row reduction scaffold."""
import ast
import difflib
import hashlib

from optimization.candidates import encode_unified_diff

AUDITED = "ed02df60c14b2803fd5eabb53b708577edeebcc33ba5d8c9d69b6770e649c0dc"
TALL = {"M03": (1024, 256), "L03": (4096, 1024)}
WIDE = {"L01": (512, 4096), "L02": (2048, 4096), "L04": (2048, 8192)}
# Each entry changes one axis of the long-row path. The separate L03 branch survives.
MENU = {
    "tile512": ("tiling_resource", 512, 128),
    "pack2": ("memory_pipeline", 1024, 128),
    "wave4": ("parallel_mapping", 1024, 256),
    "dual": ("reduction_structure", 1024, 128),
    "tile2048": ("tiling_resource", 2048, 128),
    "wave1": ("parallel_mapping", 1024, 64),
}

PACKED = '''
def _packed(M, N):
    @T.prim_func
    def packed(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=128) as row:
            sums = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(sums)
            for tile in T.serial(N // 1024):
                for i in T.Parallel(1024, coalesced_width=T.int32(2)):
                    sums[i] += T.Cast("float32", x[row, tile*1024 + i])
            T.reduce_sum(sums, total, dim=0, clear=True)
            if T.get_thread_binding() == 0:
                y[row, 0] = total[0]
    return packed

'''

DUAL = '''
def _dual(M, N):
    @T.prim_func
    def dual(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=128) as row:
            even = T.alloc_fragment((1024,), "float32")
            odd = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(even)
            T.clear(odd)
            for tile in T.serial(N // 2048):
                for i in T.Parallel(1024):
                    even[i] += T.Cast("float32", x[row, tile*2048 + i])
                    odd[i] += T.Cast("float32", x[row, tile*2048 + 1024 + i])
            for i in T.Parallel(1024):
                even[i] += odd[i]
            T.reduce_sum(even, total, dim=0, clear=True)
            if T.get_thread_binding() == 0:
                y[row, 0] = total[0]
    return dual

'''


def specialize_wide(source, choices):
    anchor = "    num_tiles = _ceil_div(N, tile_width)"
    if not choices or not choices.keys() <= WIDE.keys() or source.count(anchor) != 1:
        raise ValueError("unsupported wide-row specialization")
    branches = []
    for key, name in sorted(choices.items()):
        if name not in MENU:
            raise ValueError("unknown mechanism")
        m, n = WIDE[key]
        _, tile, threads = MENU[name]
        if n % tile or n % 2048:
            raise ValueError("unmasked tile tail")
        if name == "dual":
            body = "return _dual(M, N)"
        elif name == "pack2":
            body = "return _packed(M, N)"
        elif tile != 1024:
            body = f"tile_width = {tile}"
        else:
            body = f"threads = {threads}"
        branches.append(f"    if (M, N) == ({m}, {n}) and block == 256 and threads == 128:\n        {body}\n")
    helpers = (PACKED if "pack2" in choices.values() else "") + (DUAL if "dual" in choices.values() else "")
    return source.replace("def _make_kernel(", helpers + "def _make_kernel(", 1).replace(
        anchor, "".join(branches) + anchor)


def dispatch(choices):
    if not choices or not set(choices) <= TALL.keys():
        raise ValueError("unregistered shape")
    branches = []
    for key, pair in sorted(choices.items()):
        rows, lanes = pair
        if type(rows) is not int or type(lanes) is not int or rows not in (1, 2, 4) or lanes not in (64, 128, 256):
            raise ValueError("unsupported grouping")
        m, n = TALL[key]
        if m % rows or n % 256 or rows * lanes > 512 or (rows, lanes) == (1, 128):
            raise ValueError("unsafe or unchanged launch")
        branches.append(f"""    if (M, N) == ({m}, {n}) and block == 256 and threads == 128:
        return _group_rows(M, N, {rows}, {lanes})
""")
    return "".join(branches)


GROUPED = '''
def _group_rows(M, N, rows, lanes):
    @T.prim_func
    def grouped(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M // rows, threads=rows * lanes) as bx:
            partial = T.alloc_fragment((rows, 256), "float32")
            total = T.alloc_fragment((rows,), "float32")
            T.clear(partial)
            for tile in T.serial(N // 256):
                for r, lane in T.Parallel(rows, 256):
                    partial[r, lane] += T.Cast("float32", x[bx * rows + r, tile * 256 + lane])
            T.reduce_sum(partial, total, dim=1, clear=True)
            for r in T.Parallel(rows):
                y[bx * rows + r, 0] = total[r]
    return grouped

'''


def materialize(store, parent, shape_spec, choices, *, wide=None):
    """Always rebuild the combined dispatch from the verified original source."""
    entry = parent.manifest["entry"]
    raw = parent.files[entry]
    if len(parent.files) != 1 or hashlib.sha256(raw).hexdigest() != AUDITED:
        raise ValueError("unsupported generated parent")
    source = raw.decode()
    revised = source.replace("def _make_kernel(", GROUPED + "def _make_kernel(", 1)
    anchor = "    if _is_power_of_two(block):"
    if revised.count(anchor) != 1:
        raise ValueError("unrecognized dispatch site")
    revised = revised.replace(anchor, dispatch(choices) + anchor)
    if wide:
        revised = specialize_wide(revised, wide)
    ast.parse(revised)
    diff = difflib.unified_diff(source.splitlines(True), revised.splitlines(True),
                                fromfile="a/" + entry, tofile="b/" + entry)
    return store.apply("reduce_sum_v1", parent.id, encode_unified_diff(diff), shape_spec=shape_spec)
