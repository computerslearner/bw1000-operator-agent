"""Match diagnostics from the installed TileLang compiler to the submitted module."""
import ast
import re

API_FACTS = (
    "On this target, an ordinary T.alloc_var(dtype) binding is a scalar in the DSL. "
    "Assign the scalar by name. An indexed writable fragment requires a buffer allocation. "
    "T.Parallel bodies admit elementwise operations. T.clear and T.fill are tile fills; "
    "T.copy is a tile copy. Keep whole-tile operations outside the parallel body."
)
TILE_OPS = {"clear": "fill", "fill": "fill", "copy": "copy"}
FRAME = re.compile(r'File "/candidate/([^"\n]+)", line (\d+)')


def api_name(node):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "T":
        return node.attr
    return None


def bound_names(node):
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return [node.id]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.alias):
        return [node.asname or node.name.split(".")[0]]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.ExceptHandler):
        return [node.name]
    return []


def inspect_source(name, source):
    """Conservative syntactic candidates. They never reject or rewrite a module."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    imports = [alias for stmt in tree.body if isinstance(stmt, ast.Import) for alias in stmt.names
               if alias.name == "tilelang.language" and alias.asname == "T"]
    if len(imports) != 1 or any("T" in bound_names(n) for n in ast.walk(tree) if n is not imports[0]):
        return []
    lines = source.splitlines()
    found = []

    def record(node, kind, origin, **fields):
        found.append(dict(file=name, line=node.lineno, source=lines[node.lineno - 1].strip()[:300],
                          kind=kind, origin_line=origin.lineno, **fields))

    def suite(stmts, parallel=None):
        scalars = {}
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scalars.pop(stmt.name, None)
                continue
            targets = stmt.targets if isinstance(stmt, ast.Assign) else (
                [stmt.target] if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) else [])
            for target in targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    binding = scalars.get(target.value.id)
                    if binding:
                        record(target, "indexed_scalar_write", binding, variable=target.value.id)
            if parallel and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                op = api_name(stmt.value.func)
                if op in TILE_OPS:
                    record(stmt.value, "tile_op_in_parallel", parallel, api=op, lowered=TILE_OPS[op])
            for field in ("body", "orelse"):
                body = getattr(stmt, field, [])
                if body:
                    scope = parallel
                    if (field == "body" and isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call)
                            and api_name(stmt.iter.func) == "Parallel"):
                        scope = stmt
                    suite(body, scope)
            # Track only unambiguous allocations and writes in the same statement list.
            for node in ast.walk(stmt):
                for symbol in bound_names(node):
                    scalars.pop(symbol, None)
            if (len(targets) == 1 and isinstance(targets[0], ast.Name)
                    and isinstance(stmt, (ast.Assign, ast.AnnAssign)) and isinstance(stmt.value, ast.Call)
                    and api_name(stmt.value.func) == "alloc_var" and len(stmt.value.args) == 1
                    and not stmt.value.keywords):
                scalars[targets[0].id] = stmt

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(api_name(d) == "prim_func" for d in node.decorator_list):
            suite(node.body)
    return sorted(found, key=lambda row: row["line"])


def compiler_feedback(files, log):
    """Frames are observations. Tile-op locations without a device source span are matches."""
    frames = []
    for name, number in reversed(FRAME.findall(log)):
        lines = files.get(name, "").splitlines()
        line = int(number)
        if 0 < line <= len(lines):
            frame = {"file": name, "line": line, "source": lines[line - 1].strip()[:300]}
            if frame not in frames:
                frames.append(frame)
    last = next((s.strip() for s in reversed(log.splitlines())
                 if re.match(r"^(?:[\w.]+Error|Error):", s.strip())), "")
    matches = []
    for name, source in files.items():
        for row in inspect_source(name, source):
            if row["kind"] == "indexed_scalar_write":
                if ("'BufferLoad' object does not support item assignment" in last and frames
                        and (name, row["line"]) == (frames[0]["file"], frames[0]["line"])):
                    matches.append({**row, "basis": "compiler_frame", "hint": "Inspect the scalar declaration and its indexed write."})
            elif ("Only elementwise operations are allowed inside a parallel loop" in last
                  and "tl.tileop." + row["lowered"] + '"' in last):
                matches.append({**row, "basis": "lowered_op_and_lexical_scope",
                                "hint": "Inspect the tile call and its enclosing parallel loop. The lowering did not identify a unique source line."})
    return {"compiler_error": last[:650], "candidate_frames": frames[:6], "matches": matches[:8]}
