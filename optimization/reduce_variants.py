"""Exact-parent transforms for the audited v2 FP32 row reduction scaffold."""
import ast
import difflib
import hashlib

from optimization.candidates import encode_unified_diff

AUDITED = "ed02df60c14b2803fd5eabb53b708577edeebcc33ba5d8c9d69b6770e649c0dc"
TALL = {"M03": (1024, 256), "L03": (4096, 1024)}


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


def materialize(store, parent, shape_spec, choices):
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
    ast.parse(revised)
    diff = difflib.unified_diff(source.splitlines(True), revised.splitlines(True),
                                fromfile="a/" + entry, tofile="b/" + entry)
    return store.apply("reduce_sum_v1", parent.id, encode_unified_diff(diff), shape_spec=shape_spec)
