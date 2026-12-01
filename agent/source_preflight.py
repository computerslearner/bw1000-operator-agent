"""Validate source structure without importing or executing candidate Python."""
import ast
from pathlib import PurePosixPath

from optimization.candidates import source_name, validate_entry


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


def validate_sources(files, entry, shape_arity=None):
    validate_entry(entry, files)
    trees={}
    for name,content in files.items():
        source_name(name)
        if name.endswith(".py"):
            trees[name]=ast.parse(content.decode("utf-8"),filename=name)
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
    positional=args.posonlyargs+args.args
    if shape_arity is not None:
        if len(positional)-len(args.defaults)>shape_arity or (args.vararg is None and len(positional)<shape_arity):
            raise ValueError("build positional parameters differ from task shape axes")
    return {"status":"passed","python_files":sorted(trees),"entry":entry,"shape_arity":shape_arity,
            "checks":["syntax","entry_resolution","build_signature","placeholder_detection"],
            "numeric_validation":"bound task contract and device correctness checks"}
