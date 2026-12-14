"""Exact-parent transforms for the audited v2 FP32 row reduction scaffold."""
import ast
import difflib
import hashlib

from optimization.candidates import encode_unified_diff
from optimization.reduce_program import PROGRAMS, emit
from optimization import reduce_schedule

AUDITED = "ed02df60c14b2803fd5eabb53b708577edeebcc33ba5d8c9d69b6770e649c0dc"
TALL = {"M03": (1024, 256), "L03": (4096, 1024)}
WIDE = {"L01": (512, 4096), "L02": (2048, 4096), "L04": (2048, 8192)}
ROW_GROUPS = {"rows2": 2, "rows4": 4}
ADAPTIVE = {"pack4": 128, "unroll": 128, "wave64": 64}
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


def adaptive_kernel(name):
    """One change to the wide-row load, serial loop or wave mapping."""
    threads = ADAPTIVE[name]
    loop = "T.unroll(N // 1024, explicit=True)" if name == "unroll" else "T.serial(N // 1024)"
    width = ", coalesced_width=T.int32(4)" if name == "pack4" else ""
    return f'''
def _adaptive_{name}(M, N):
    @T.prim_func
    def wide(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads={threads}) as row:
            sums = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(sums)
            for tile in {loop}:
                for i in T.Parallel(1024{width}):
                    sums[i] += T.Cast("float32", x[row, tile*1024 + i])
            T.reduce_sum(sums, total, dim=0, clear=True)
            if T.get_thread_binding() == 0:
                y[row, 0] = total[0]
    return wide

'''


def specialize_inline(source, choices, wide):
    """Original inline path, retained for replay of archived candidates."""
    tree = ast.parse(source)
    builds = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build"]
    if len(builds) != 1:
        raise ValueError("expected one inline build")
    build = builds[0]
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if (ast.unparse(build.args) != "*shape_axes, block=256, threads=128"
            or ast.unparse(build.body[-1]) != "return tilelang.compile(reduce_sum_fp16, target=_target())"
            or not {"M", "N", "T", "block", "threads"} <= names
            or any(isinstance(n, ast.FunctionDef) and n.name in ("_group_rows", "_packed", "_wide_group")
                   for n in ast.walk(tree))):
        raise ValueError("unsupported inline build")
    helpers, branches = inline_parts(source, choices, wide)
    lines = source.splitlines(keepends=True)
    offset = build.body[-1].lineno - 1
    lines.insert(offset, "".join(
        f"    if (M, N) == {shape} and block == 256 and threads == 128:\n"
        f"        return tilelang.compile({value}, target=_target())\n" for shape, value in branches))
    lines.insert(build.lineno - 1, helpers)
    return "".join(lines)


def inline_parts(source, choices, wide):
    dispatch(choices)
    if not set(wide) <= WIDE.keys():
        raise ValueError("unknown wide shape")
    helpers = GROUPED
    if "pack2" in wide.values():
        helpers += PACKED
    if set(wide.values()) & ROW_GROUPS.keys():
        helpers += GROUPED.replace("_group_rows", "_wide_group").replace("256", "1024")
    for name in sorted(set(wide.values()) & ADAPTIVE.keys()):
        if "_adaptive_" + name in source:
            raise ValueError("adaptive helper name collision")
        helpers += adaptive_kernel(name)
    for name in sorted(set(wide.values()) & PROGRAMS.keys()):
        if "_program_" + name in source:
            raise ValueError("program helper name collision")
        helpers += emit(name)
    branches = []
    for key, pair in sorted(choices.items()):
        branches.append((TALL[key], f"_group_rows(M, N, {pair[0]}, {pair[1]})"))
    for key, mechanism in sorted(wide.items()):
        if mechanism == "pack2" and key == "L01":
            value = "_packed(M, N)"
        elif mechanism in ROW_GROUPS and key in ("L02", "L04"):
            value = f"_wide_group(M, N, {ROW_GROUPS[mechanism]}, 128)"
        elif mechanism in ADAPTIVE and key in ("L02", "L04"):
            value = f"_adaptive_{mechanism}(M, N)"
        elif mechanism in PROGRAMS and key in ("L02", "L04"):
            value = f"_program_{mechanism}(M, N)"
        elif mechanism.startswith("stream_") and key == "L04":
            if "_stream_l04" in source:
                raise ValueError("L04 helper collision")
            helpers += reduce_schedule.emit(mechanism)
            value = "_stream_l04(M, N)"
        else:
            raise ValueError("unsupported inline specialization")
        branches.append((WIDE[key], value))
    return helpers, branches


def route_compile(source, choices, wide):
    """Wrap only the PrimFunc argument. Preserve target, wrappers and fallback."""
    helpers, branches = inline_parts(source, choices, wide)
    router = "\ndef _reduce_route(original, dims, block, threads):\n    M, N = dims\n"
    for shape, value in branches:
        predicate = f"(M, N) == {shape}"
        if value == "_stream_l04(M, N)":
            # The original 8-tile left fold exceeded the fixed CPU tolerance on
            # the 4096-row expansion. Keep its replacement independently gated.
            if wide["L04"].startswith("stream_fold_"):
                helpers += reduce_schedule.emit(wide["L04"], balanced=True)
                router += ("    if (M, N) == (4096, 8192) and block == 256 and threads == 128:\n"
                           "        return _balanced_l04(M, N)\n")
            predicate = "N == 8192 and 256 <= M < 4096"
        router += (f"    if {predicate} and block == 256 and threads == 128:\n"
                   f"        return {value}\n")
    router += "    return original\n\n"
    return wrap_compile(source, helpers, router)


def wrap_compile(source, helpers, router):
    """Inject trusted helpers without changing the generated ABI or compile options."""
    tree = ast.parse(source)
    builds = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="build"]
    if len(builds) != 1 or builds[0].decorator_list:
        raise ValueError("expected one plain build")
    build = builds[0]
    args = build.args
    if (not args.vararg or args.args or args.posonlyargs or args.kwarg
            or {a.arg for a in args.kwonlyargs} != {"block","threads"}):
        raise ValueError("unsupported build ABI")
    imports = {(a.name,a.asname) for n in tree.body if isinstance(n,ast.Import) for a in n.names}
    if not {("tilelang",None),("tilelang.language","T")} <= imports:
        raise ValueError("unexpected TileLang bindings")
    calls = [call for call in ast.walk(build) if isinstance(call,ast.Call)
             and ast.unparse(call.func) == "tilelang.compile"]
    if len(calls) != 1 or not calls[0].args or isinstance(calls[0].args[0],ast.Starred):
        raise ValueError("ambiguous compile site")
    call = calls[0]
    if not any(isinstance(stmt,(ast.Assign,ast.AnnAssign,ast.Return)) and stmt.value is call
               for stmt in build.body):
        raise ValueError("compile must be in build scope")
    reserved = {f.name for f in ast.parse(helpers+router).body}
    if any(getattr(n,"name",None) in reserved or getattr(n,"id",None) in reserved
           or getattr(n,"arg",None) in reserved or getattr(n,"asname",None) in reserved
           for n in ast.walk(tree)):
        raise ValueError("dispatch helper collision")
    # AST offsets count UTF-8 bytes. Keep all original lines outside this expression.
    raw = source.encode()
    offsets = [0]
    for line in raw.splitlines(True):
        offsets.append(offsets[-1]+len(line))
    arg = call.args[0]
    left = offsets[arg.lineno-1]+arg.col_offset
    right = offsets[arg.end_lineno-1]+arg.end_col_offset
    insert = offsets[build.lineno-1]
    result = (raw[:insert] + (helpers+router).encode() + raw[insert:left] +
              b"_reduce_route((" + raw[left:right] +
              f"), {args.vararg.arg}, block, threads)".encode() + raw[right:]).decode()
    ast.parse(result)
    return result


def materialize(store, parent, shape_spec, choices, *, wide=None, verified_hash=None):
    """Always rebuild the combined dispatch from the verified original source."""
    entry = parent.manifest["entry"]
    raw = parent.files[entry]
    digest = hashlib.sha256(raw).hexdigest()
    if len(parent.files) != 1 or digest != (verified_hash or AUDITED):
        raise ValueError("unsupported generated parent")
    source = raw.decode()
    if verified_hash and digest not in (AUDITED, reduce_schedule.PARENT_SHA):
        revised = route_compile(source, choices, wide or {})
    elif digest == AUDITED and (wide or {}).get("L04","").startswith("stream_"):
        revised = route_compile(source, choices, wide)
    elif digest == AUDITED:
        revised = source.replace("def _make_kernel(", GROUPED + "def _make_kernel(", 1)
        anchor = "    if _is_power_of_two(block):"
        if revised.count(anchor) != 1:
            raise ValueError("unrecognized dispatch site")
        revised = revised.replace(anchor, dispatch(choices) + anchor)
        if wide:
            revised = specialize_wide(revised, wide)
    else:
        revised = specialize_inline(source, choices, wide or {})
    ast.parse(revised)
    diff = difflib.unified_diff(source.splitlines(True), revised.splitlines(True),
                                fromfile="a/" + entry, tofile="b/" + entry)
    return store.apply("reduce_sum_v1", parent.id, encode_unified_diff(diff), shape_spec=shape_spec)
