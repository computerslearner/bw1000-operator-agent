"""Select registered TileLang implementations without importing generated modules."""
import ast
import hashlib
import textwrap


def route(source, dims):
    """Resolve only the literal dispatch forms emitted by the v2 builders."""
    functions = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    fn = functions["build"]
    cfg = None
    call = None
    if not any(isinstance(n, ast.With) for n in ast.walk(fn)):
        for node in fn.body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "cfg":
                cfg = ast.literal_eval(node.value.func.value).get(tuple(dims))
            if isinstance(node, ast.If):
                test = node.test
                if ast.unparse(test) == "cfg is None":
                    match = cfg is None
                elif isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.Eq):
                    match = tuple(dims) == ast.literal_eval(test.comparators[0])
                else:
                    raise ValueError("unknown dispatch condition")
                if match:
                    call = node.body[0].value
                    break
            if isinstance(node, ast.Return):
                call = node.value
                break
        if not isinstance(call, ast.Call):
            raise ValueError("missing dispatch")
        inner = call.args[0] if ast.unparse(call.func) == "tilelang.compile" else call
        fn = functions[inner.func.id]
    kernel, = [n for n in ast.walk(fn) if isinstance(n, ast.With)
               and isinstance(n.items[0].context_expr, ast.Call)
               and ast.unparse(n.items[0].context_expr.func) == "T.Kernel"]
    return dict(function=fn.name, call=ast.unparse(call) if call else "build",
                config=cfg, code=ast.get_source_segment(source, fn), line=kernel.lineno,
                sha256=hashlib.sha256(source.encode()).hexdigest())


OPS = set("alloc_fragment alloc_shared alloc_local Cast float32 float16 int32 Parallel serial "
          "Pipelined clear fill copy reduce_sum reduce_max gemm if_then_else sqrt rsqrt exp "
          "max min ceildiv".split())
ALLOWED = (ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If, ast.Tuple,
           ast.Call, ast.keyword, ast.Name, ast.Attribute, ast.Load, ast.Store, ast.Constant,
           ast.Subscript, ast.Slice, ast.Compare, ast.cmpop, ast.BinOp, ast.UnaryOp, ast.UAdd,
           ast.USub, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.BitAnd,
           ast.BitOr, ast.BoolOp, ast.And, ast.Or)


def validate(body, matrix):
    """Reject host operations, unbound names and mutations of protected buffers.

    This grammar complements the device-only compiler sandbox. It does not
    establish numerical equivalence, indexing safety or performance.
    """
    if not isinstance(body, str) or len(body) > 6000 or not body.isascii():
        raise ValueError("expected a short ASCII TileLang body")
    tree = ast.parse(textwrap.dedent(body).strip())
    nodes = list(ast.walk(tree))
    if not tree.body:
        raise ValueError("empty body: supply all editable statements")
    if any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in nodes):
        raise ValueError("placeholder: replace ... with complete TileLang source")
    if len(nodes) > 1050:
        raise ValueError("body too complex")
    args = set(("m n k bm bn bk nt bx by steps A B acc" if matrix
                else "M N X Gamma Beta row Y").split())
    mutable = {"acc"} if matrix else {"Y"}
    local = set()
    allocated = set()
    for node in nodes:
        if not isinstance(node, ALLOWED):
            raise ValueError("unsupported syntax " + type(node).__name__)
        if isinstance(node, ast.Constant):
            v = node.value
            if v not in ("float16", "float32", "int32") and (
                    type(v) not in (bool, int, float) or not abs(v) <= 65536):
                raise ValueError("invalid literal")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private names prohibited")
        if isinstance(node, ast.For):
            if not isinstance(node.target, (ast.Name, ast.Tuple)) or any(
                    isinstance(n, ast.Subscript) for n in ast.walk(node.target)):
                raise ValueError("loop indexes must be names")
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name)
                and node.value.id == "T" and node.attr in OPS):
            raise ValueError("unknown TileLang intrinsic " + node.attr)
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
            raise ValueError("only T.* calls allowed")
        if isinstance(node, ast.For) and not (isinstance(node.iter, ast.Call)
                and ast.unparse(node.iter.func) in ("T.Parallel", "T.serial", "T.Pipelined")):
            raise ValueError("use a bounded TileLang loop")
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            dst = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(node, ast.Assign) and len(node.targets) != 1:
                raise ValueError("use single assignments")
            if not isinstance(dst, (ast.Name, ast.Subscript)):
                raise ValueError("use scalar or indexed assignments")
            if isinstance(dst, ast.Name) and isinstance(node.value, ast.Call):
                if ast.unparse(node.value.func).startswith("T.alloc_"):
                    mutable.add(dst.id)
                    allocated.add(id(dst))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id in args | {"T"}:
                raise ValueError("cannot rebind " + node.id)
            local.add(node.id)
    def check_dst(expr):
        while isinstance(expr, ast.Subscript):
            expr = expr.value
        if not isinstance(expr, ast.Name) or expr.id not in mutable:
            raise ValueError("write outside local/output buffers")
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id in mutable and id(node) not in allocated:
                raise ValueError("cannot alias allocated buffer")
        if isinstance(node, ast.Name) and node.id not in args | local | {"T"}:
            raise ValueError("undefined " + node.id)
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise ValueError("attribute store prohibited")
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            check_dst(node)
        if isinstance(node, ast.Call):
            if node.func.attr == "gemm" and node.keywords:
                raise ValueError("T.gemm(a,b,acc) takes three positional operands only; cast inputs explicitly")
            pos = {"clear":0, "fill":0, "copy":1, "reduce_sum":1, "reduce_max":1,
                   "gemm":2}.get(node.func.attr)
            if pos is not None:
                if len(node.args) <= pos:
                    raise ValueError("missing destination")
                check_dst(node.args[pos])
                if node.func.attr == "gemm" and len(node.args)!=3:
                    raise ValueError("T.gemm requires three arguments")
            if any(kw.arg not in ("dim", "clear", "num_stages") for kw in node.keywords):
                raise ValueError("unknown keyword")
    if matrix:
        if not any(isinstance(n, ast.Call) and n.func.attr == "gemm" for n in nodes):
            raise ValueError("retain matrix multiply")
    elif not any(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                 and ast.unparse(n.value) == "Y" for n in nodes):
        raise ValueError("missing Y store")
    return ast.unparse(tree)


def split_region(src, dims):
    info = route(src, dims)
    matrix = len(dims) == 3
    fn = ast.parse(info["code"]).body[0]
    kernel, = [n for n in ast.walk(fn) if isinstance(n, ast.With)]
    lines = info["code"].splitlines(keepends=True)
    if matrix:
        if not fn.name.startswith("_make_") or ast.unparse(kernel.body[1].targets[0]) != "acc":
            raise ValueError("requires registered MMAC implementation")
        first, end = kernel.body[3], kernel.body[-1].lineno - 1
    else:
        if fn.name != "build" or "kernel_threads = 1" not in info["code"]:
            raise ValueError("requires single-thread LayerNorm G0")
        first, end = kernel.body[0], kernel.end_lineno
    i = first.lineno-1
    info.update(prefix="".join(lines[:i]), body=textwrap.dedent("".join(lines[i:end])),
                suffix="".join(lines[end:]), indent=first.col_offset)
    return info


def signature(body, threads, tile=None):
    """Canonical local bindings only. Never reorder floating point operations."""
    tree = ast.parse(validate(body, tile is not None))
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.setdefault(node.id, "_local" + str(len(names)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
    key = repr((threads, tuple(tile or ()), ast.dump(tree)))
    return hashlib.sha256(key.encode()).hexdigest()


def launch(part):
    call = ast.parse(part["call"], mode="eval").body
    return [ast.literal_eval(a) for a in call.args[-4:]]


def rewrite(source, dims, digest, program, threads, tile=None):
    """Rebuild a single specialization, retaining the immutable dispatch for all other shapes."""
    part = split_region(source, dims)
    if digest != part["sha256"]:
        raise ValueError("wrong source parent")
    matrix = len(dims) == 3
    body = validate(program, matrix)
    if type(threads) is not int or threads not in (64, 128, 256, 512, 1024):
        raise ValueError("invalid wave count")
    if matrix:
        call = ast.parse(part["call"], mode="eval").body
        if tile is not None:
            from optimization.inherited_program import Mapping
            if len(tile) != 3 or any(type(x) is not int for x in tile):
                raise ValueError("expected integer BM, BN, BK")
            peel = "k//bk" in part["prefix"] and "k-1" in part["suffix"]
            cfg = Mapping(*tile, threads, "peel" if peel else "direct")
            if not cfg.allowed(dims, "Bias" in part["prefix"]) or (
                    not peel and any(d % b for d, b in zip(dims, tile))):
                raise ValueError("illegal tile, wave count or unprotected remainder")
            call.args[-4:] = [ast.Constant(x) for x in (*tile, threads)]
        elif threads != ast.literal_eval(call.args[-1]):
            raise ValueError("keep matrix launch fixed")
        call.func.id = "_body_variant"
        result = ast.unparse(call).replace("m, n, k,", "*dims,")
    else:
        result = "_body_variant(*dims,block=block,threads=threads)"
    clone = part["prefix"] + textwrap.indent(body, " "*part["indent"]) + "\n" + part["suffix"]
    clone = clone.replace("def "+part["function"]+"(", "def _body_variant(", 1)
    if not matrix:
        clone = clone.replace("kernel_threads = 1", f"kernel_threads = {threads}", 1)
    if "_body_variant" in source or source.count("def build(") != 1:
        raise ValueError("requires immutable anchor")
    code = source.replace("def build(", "def _body_fallback(", 1).rstrip()
    code += "\n\n"+clone.rstrip()+"\n\ndef build(*dims, block=256, threads=128):\n"
    code += f"    if dims == {tuple(dims)!r}:\n        return {result}\n"
    code += "    return _body_fallback(*dims,block=block,threads=threads)\n"
    ast.parse(code)
    return code
