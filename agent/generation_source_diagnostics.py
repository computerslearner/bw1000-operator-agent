"""Match diagnostics from the installed TileLang compiler to the submitted module."""
import ast
import re

API_FACTS = (
    "On this target, an ordinary T.alloc_var(dtype) binding is a scalar in the DSL. "
    "Assign the scalar by name. An indexed writable fragment requires a buffer allocation. "
    "T.Parallel bodies admit elementwise operations. T.clear and T.fill are tile fills; "
    "T.copy is a tile copy. Keep whole-tile operations outside the parallel body."
    " Use eagerly evaluated T.Tensor parameter annotations on @T.prim_func. On this build, "
    "postponing them with from __future__ import annotations can fail when TileLang resolves a buffer type."
    " TileLang tensor-dependent if/else arms are separate IR regions. A plain scalar first bound "
    "inside an arm cannot be read after the conditional, even when both arms bind the same name. "
    "Keep the consuming operation inside each arm or allocate a mutable scalar in the enclosing region."
    " T.Parallel is an iterator and must be written as `for i, j in T.Parallel(...)` with"
    " explicit loop targets. Do not use `with T.Parallel(...)`. Names such as i, j, tx and"
    " lane are not implicit variables. T.alloc_fragment and T.alloc_shared allocate whole"
    " tiles, so allocation and T.clear/T.fill must stay outside an elementwise parallel body."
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
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and api_name(stmt.value.func) == "copy":
                call = stmt.value
                src = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "src"), None)
                atom = src.operand if isinstance(src, ast.UnaryOp) and isinstance(src.op, (ast.USub, ast.UAdd)) else src
                if isinstance(atom, ast.Constant) and type(atom.value) in (float, int):
                    record(call, "literal_copy_source", src, literal_type=type(atom.value).__name__)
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
                    if (field == "body" and isinstance(stmt, ast.With)
                            and any(isinstance(item.context_expr, ast.Call)
                                    and api_name(item.context_expr.func) == "Parallel" for item in stmt.items)):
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

    postponed = next((n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"
                      and any(a.name == "annotations" for a in n.names)), None)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(api_name(d) == "prim_func" for d in node.decorator_list):
            if postponed and any(isinstance(a.annotation, ast.Call) and api_name(a.annotation.func) == "Tensor"
                                 for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs):
                record(node, "postponed_tensor_annotation", postponed)
            suite(node.body)
    return sorted(found, key=lambda row: row["line"])


def branch_scope_match(source, frame, variable):
    """Only attribute direct assignments in the immediately preceding if/else."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    line = frame["line"]
    for block in ast.walk(tree):
        for field in ("body", "orelse"):
            statements = getattr(block, field, None)
            if not isinstance(statements, list):
                continue
            for branch, use in zip(statements, statements[1:]):
                if not isinstance(branch, ast.If) or not isinstance(use, (ast.Assign, ast.AnnAssign)):
                    continue
                if not (use.lineno <= line <= use.end_lineno) or use.value is None:
                    continue
                if not any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                           and node.id == variable for node in ast.walk(use.value)):
                    continue
                definitions = []
                for arm in (branch.body, branch.orelse):
                    direct = [stmt for stmt in arm if isinstance(stmt, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == variable
                                      for target in stmt.targets)]
                    if len(direct) == 1:
                        definitions.append(direct[0].lineno)
                if len(definitions) == 2:
                    return {**frame, "kind":"branch_scoped_scalar", "variable":variable,
                            "origin_line":branch.lineno, "definition_lines":definitions,
                            "basis":"compiler_variable_and_use_frame",
                            "hint":"Inspect both branch-local definitions and the later read. "
                                   "Give the value a valid lifetime through its consumer."}
    return None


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
    region = re.search(r"Immutable variable `([A-Za-z_]\w*)` is used outside its defining region", last)
    if region and frames:
        frame = frames[0]
        match = branch_scope_match(files[frame["file"]], frame, region.group(1))
        if match:
            matches.append(match)
    for name, source in files.items():
        for row in inspect_source(name, source):
            if row["kind"] == "indexed_scalar_write":
                if ("'BufferLoad' object does not support item assignment" in last and frames
                        and (name, row["line"]) == (frames[0]["file"], frames[0]["line"])):
                    matches.append({**row, "basis": "compiler_frame", "hint": "Inspect the scalar declaration and its indexed write."})
            elif row["kind"] == "literal_copy_source":
                expected = f"ValueError: Unsupported argument type for to_buffer_region: <class '{row['literal_type']}'>"
                if last == expected and frames and (name, row["line"]) == (frames[0]["file"], frames[0]["line"]):
                    matches.append({**row, "basis": "compiler_frame_and_literal_type",
                                    "hint": "T.copy takes a source region. Use the literal in scalar arithmetic or initialize a whole buffer with T.fill outside an elementwise parallel body."})
            elif row["kind"] == "postponed_tensor_annotation":
                if ("Forward references must evaluate to types. Got buffer." in last and
                        any(f["file"] == name and f["line"] == row["line"] for f in frames)):
                    matches.append({**row, "basis": "compiler_frame_and_future_import",
                                    "hint": "The deferred annotation resolved to a buffer. Inspect the module's future import and evaluate Tensor parameter annotations eagerly."})
            elif ("Only elementwise operations are allowed inside a parallel loop" in last
                  and "tl.tileop." + row["lowered"] + '"' in last):
                matches.append({**row, "basis": "lowered_op_and_lexical_scope",
                                "hint": "Inspect the tile call and its enclosing parallel loop. The lowering did not identify a unique source line."})
    result = {"compiler_error": last[:650], "candidate_frames": frames[:6], "matches": matches[:8]}
    device_error = re.search(
        r"(?m)^[ \t]*([^\n:]+?\.(?:cc|cpp|cxx|hip|cu|h|hh|hpp|hxx)):(\d+):(\d+): (?:fatal )?error: ([^\n]+)", log
    )
    if device_error:
        file, line, column, message = device_error.groups()
        result["device_compiler_error"] = {
            "file": file.strip().rsplit("/", 1)[-1], "line": int(line),
            "column": int(column), "message": message[:650],
        }
        # Clang can report overload resolution in a platform header, then name the generated call.
        diagnostic_tail = re.split(r"(?m)^.*?:\d+:\d+: (?:fatal )?error:", log[device_error.end():], maxsplit=1)[0]
        for note in re.finditer(
            r"(?m)^[ \t]*([^\n:]+?\.(?:cc|cpp|cxx|hip|cu)):(\d+):(\d+): note: "
            r"((?:while substituting|in instantiation of|in call to)[^\n]+)", diagnostic_tail
        ):
            path, line, column, message = note.groups()
            result["device_instantiation_site"] = {
                "file": path.strip().rsplit("/", 1)[-1], "line": int(line),
                "column": int(column), "message": message[:650],
            }
            break
    return result


def rejected_module_feedback(feedback, state, raw, model):
    """Return the model's own rejected bytes as feedback only. They cannot become a patch parent."""
    if (state.get("stage") != "generate" or not state.get("attempts")
            or state["attempts"][-1].get("kind") != "source"
            or model.get("generation_policy") != "contract_source_v6"):
        return
    choices = raw.get("choices") or []
    if not choices or choices[0].get("finish_reason") != "stop":
        return
    from agent.generation_contract import source_text
    text = (choices[0].get("message") or {}).get("content")
    try:
        source, transport = source_text(text, model.get("generation_transport"))
    except ValueError:
        return
    syntax_error = None
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        if not re.search(r"^def[ \t]+build[ \t]*\(", source, re.MULTILINE):
            return
        syntax_error = {"line": error.lineno, "column": error.offset, "message": error.msg,
                        "statement": (error.text or "").rstrip("\r\n")[:400]}
    else:
        if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
            return
    feedback["rejected_module"] = {
        "source": source, "sha256": transport["source_sha256"],
        "reason": state.get("error"), "registered": False,
    }
    if syntax_error is not None:
        feedback["rejected_module"]["syntax_error"] = syntax_error
