"""Validate source structure without importing or executing candidate Python."""
import ast
import difflib
import json
import re
from inspect import Parameter, Signature
from pathlib import PurePosixPath

from optimization.candidates import source_name, validate_entry
from optimization.dispatch_policy import audit_matmul_source_dispatch


def validate_shape_scope(parent_files, child_files, decision, shape_rows):
    """Require a real compile-time shape guard for a partial-shape patch.

    A structured decision can claim ``candidate_scope=shape_family`` while the
    edit changes the single builder used by every geometry.  That silently
    turns a targeted experiment into an all-shape experiment and makes the
    model's unchanged-shapes declaration meaningless.  For a partial patch we
    therefore require a newly added ``if``/``elif`` guard containing the full
    registered geometry of each affected shape.  General candidates remain
    free to edit the common path.
    """
    if not isinstance(decision, dict) or decision.get("candidate_scope") != "shape_family":
        return
    affected = set(decision.get("affected_shapes", ()))
    unchanged = set(decision.get("unchanged_shapes", ()))
    if not affected or not unchanged:
        return
    rows = {row.get("shape_id"): row for row in shape_rows or ()
            if isinstance(row, dict) and isinstance(row.get("shape_id"), str)}
    missing = affected - set(rows)
    if missing:
        raise ValueError("shape-scope audit references unknown affected shapes: " + ", ".join(sorted(missing)))
    added_guards = []
    names = set(parent_files) | set(child_files)
    for name in sorted(names):
        before = parent_files.get(name, b"").decode("utf-8") if isinstance(parent_files.get(name, b""), bytes) else str(parent_files.get(name, ""))
        after = child_files.get(name, b"").decode("utf-8") if isinstance(child_files.get(name, b""), bytes) else str(child_files.get(name, ""))
        for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm=""):
            if line.startswith("+") and not line.startswith("+++"):
                text = line[1:].strip()
                if re.search(r"\b(?:if|elif)\b", text):
                    added_guards.append(text)
    if not added_guards:
        raise ValueError("shape-scope patch must add an explicit if/elif dispatch guard")
    for shape_id in sorted(affected):
        values = rows[shape_id].get("values")
        if (not isinstance(values, list) or not values
                or any(type(value) is not int or value <= 0 for value in values)):
            raise ValueError(f"shape-scope audit has invalid geometry for {shape_id}")
        if not any(all(re.search(rf"(?<![0-9]){value}(?![0-9])", guard)
                       for value in values) for guard in added_guards):
            raise ValueError(
                f"shape-scope patch must guard the full registered geometry of {shape_id}"
            )


def has_implementation_ellipsis(tree):
    annotations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            annotations.append(node.annotation)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            annotations.append(node.returns)
    type_arguments = set()
    for annotation in annotations:
        for item in ast.walk(annotation):
            if isinstance(item, ast.Subscript) and isinstance(item.slice, ast.Tuple):
                type_arguments.update(item.slice.elts)
    return any(isinstance(n, ast.Constant) and n.value is Ellipsis and n not in type_arguments
               for n in ast.walk(tree))


def build_signature(args):
    positional = args.posonlyargs + args.args
    required = len(positional) - len(args.defaults)
    parameters = []
    for index, arg in enumerate(positional):
        kind = Parameter.POSITIONAL_ONLY if index < len(args.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD
        default = Parameter.empty if index < required else None
        parameters.append(Parameter(arg.arg, kind, default=default))
    if args.vararg:
        parameters.append(Parameter(args.vararg.arg, Parameter.VAR_POSITIONAL))
    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
        default = Parameter.empty if default_node is None else None
        parameters.append(Parameter(arg.arg, Parameter.KEYWORD_ONLY, default=default))
    if args.kwarg:
        parameters.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
    return Signature(parameters)


def check_returned_kernel(build):
    """Reject a plainly returned closure requiring kwargs the launcher cannot send."""
    if not build.body or not isinstance(build.body[-1], ast.Return):
        return
    value = build.body[-1].value
    if not isinstance(value, ast.Name):
        return
    definitions = [n for n in build.body if isinstance(n, ast.FunctionDef) and n.name == value.id]
    if len(definitions) != 1 or definitions[0].decorator_list:
        return
    closure = definitions[0]
    for statement in build.body[build.body.index(closure)+1:-1]:
        if any((isinstance(n, ast.Name) and n.id == value.id and isinstance(n.ctx, ast.Store))
               or (isinstance(n, (ast.ClassDef, ast.AsyncFunctionDef, ast.FunctionDef)) and n.name == value.id)
               for n in ast.walk(statement)):
            return
    args = closure.args
    required = [a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None]
    if required:
        raise ValueError(f"returned kernel at line {closure.lineno} requires keyword-only {required}. "
                         "All inputs and the final output buffer are passed positionally. "
                         "Use explicit positional parameters or unpack the last item of *args.")


def validate_sources(files, entry, shape_arity=None, *, archived_parent=False):
    validate_entry(entry, files)
    trees={}
    dispatch_audits=[]
    for name,content in files.items():
        source_name(name)
        if name.endswith(".py"):
            try:
                trees[name]=ast.parse(content.decode("utf-8"),filename=name)
            except SyntaxError as error:
                if shape_arity is not None:
                    # Generation records SyntaxError verbatim. Campaign edits
                    # use the unbound parser and expect a recoverable ValueError.
                    raise
                raise ValueError(f"invalid candidate {name}:{error.lineno}:{error.offset}: {error.msg}") from error
            if "_pick_tile" in content.decode("utf-8"):
                audit = audit_matmul_source_dispatch(content.decode("utf-8"))
                dispatch_audits.append({"file": name, **audit})
                if (audit.get("status") == "ok" and audit.get("shape_tile_branches")
                        and not audit.get("shape_override_after_generic")):
                    raise ValueError(
                        "shape-specific MatMul tile assignment is overwritten by a later generic branch: "
                        + json.dumps(audit, ensure_ascii=False, sort_keys=True)
                    )
    visited=set()
    def find_build(name):
        if name in visited:
            raise ValueError("build import cycle")
        visited.add(name)
        tree=trees.get(name)
        if tree is None:
            raise ValueError("build module is missing from the source bundle")
        functions=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name=="build"]
        if len(functions)==1 and isinstance(functions[0],ast.FunctionDef):
            return functions[0]
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.level and any(
                    a.name=="build" and a.asname in (None,"build") for a in node.names):
                parent=PurePosixPath(name).parent
                for _ in range(node.level-1):
                    if parent==PurePosixPath("."):
                        raise ValueError("build import escapes the source bundle")
                    parent=parent.parent
                module=parent.joinpath(*(node.module or "").split(".")).with_suffix(".py")
                return find_build(str(module))
        raise ValueError("entry must define or relatively import build")
    build=find_build(entry)
    if not archived_parent:
        check_returned_kernel(build)
    for tree in (() if archived_parent else trees.values()):
        aliases = {a.asname for n in tree.body if isinstance(n, ast.Import)
                   for a in n.names if a.name == "tilelang.language" and a.asname}
        for call in ast.walk(tree):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "cast" and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in aliases and len(call.args) >= 2
                    and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
                raise ValueError(f"TileLang cast argument order at line {call.lineno}: "
                                 "use T.cast(value, dtype) or T.Cast(dtype, value). "
                                 "Correct all reversed calls and preserve the rounding points.")
    if any(has_implementation_ellipsis(tree) for tree in trees.values()):
        raise ValueError("source contains an omitted implementation")
    body=[n for n in build.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)
                                        and isinstance(n.value.value,str))]
    if not body or all(isinstance(n,ast.Pass) for n in body):
        raise ValueError("build contains no implementation")
    if any(isinstance(n,ast.Raise) and isinstance(n.exc,(ast.Name,ast.Call)) and
           (n.exc.id if isinstance(n.exc,ast.Name) else getattr(n.exc.func,"id",None))=="NotImplementedError"
           for t in trees.values() for n in ast.walk(t)):
        raise ValueError("source contains an unimplemented path")
    args=build.args
    names={arg.arg for arg in args.args+args.kwonlyargs}
    if args.kwarg is None and not {"block","threads"}<=names:
        raise ValueError("build must accept block and threads keyword arguments")
    if shape_arity is not None:
        try:
            build_signature(args).bind(*([None] * shape_arity), block=None, threads=None)
        except TypeError as exc:
            raise ValueError(f"build cannot accept {shape_arity} shape arguments plus block and threads: {exc}") from exc
    return {"status":"passed","python_files":sorted(trees),"entry":entry,"shape_arity":shape_arity,
            "checks":["syntax","entry_resolution","build_signature","placeholder_detection",
                      "matmul_shape_dispatch_order"],
            "dispatch_audits": dispatch_audits,
            "numeric_validation":"bound task contract and device correctness checks"}
