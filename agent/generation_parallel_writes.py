"""Connect TileLang parallel write warnings to a public numerical failure."""
import ast
import hashlib
import re

from agent.generation_source_diagnostics import api_name, bound_names

GUIDANCE = (
    "Check which parallel iteration owns each write, including updates to intermediate "
    "fragments. Independent iterations must not read-modify-write the same destination. "
    "Use a serial accumulation or an explicit reduction when several values contribute."
)
WARNING = re.compile(
    r"verify_parallel_loop\.cc:\d+:\s*Warning: Data race detected: "
    r"\x60(?P<buffer>[A-Za-z_]\w*)\((?P<indices>[^\x60\r\n]{0,260})\)\x60\s*"
    r"is written by multiple threads in loop \((?P<axes>[^()\r\n]{1,150})\), Example:\s*$"
)
VALUE = re.compile(r"\s+([A-Za-z_]\w*)\s*=\s*(-?\d{1,20})\s*$")


def write_sites(files):
    sites = []
    for name, source in files.items():
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        aliases = [a for s in tree.body if isinstance(s, ast.Import) for a in s.names
                   if a.name == "tilelang.language" and a.asname == "T"]
        if len(aliases) != 1 or any("T" in bound_names(n) for n in ast.walk(tree) if n is not aliases[0]):
            continue
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for target in ast.walk(tree):
            if not (isinstance(target, ast.Subscript) and isinstance(target.ctx, ast.Store)
                    and isinstance(target.value, ast.Name)):
                continue
            axes, loops = [], []
            child = target
            for_scope = parents.get(child)
            while for_scope is not None:
                if isinstance(for_scope, (ast.ClassDef, ast.AsyncFunctionDef, ast.Lambda)):
                    break
                if isinstance(for_scope, ast.FunctionDef):
                    if axes and any(api_name(d) == "prim_func" for d in for_scope.decorator_list):
                        sites.append(dict(file=name, line=target.lineno, buffer=target.value.id,
                                          target=ast.unparse(target)[:200], axes=axes, loops=loops,
                                          statement=source.splitlines()[target.lineno-1].strip()[:280]))
                    break
                bindings = []
                if isinstance(for_scope, ast.For) and child in for_scope.body:
                    bindings = [(for_scope.iter, for_scope.target)]
                elif isinstance(for_scope, ast.With) and child in for_scope.body:
                    bindings = [(i.context_expr, i.optional_vars) for i in for_scope.items]
                for iterator, binding in bindings:
                    if isinstance(iterator, ast.Call) and api_name(iterator.func) == "Parallel" and binding:
                        loops.append(for_scope.lineno)
                        axes.extend(n.id for n in ast.walk(binding) if isinstance(n, ast.Name))
                child, for_scope = for_scope, parents.get(for_scope)
    return sites


def parallel_write_feedback(files, log, failures):
    public = next((r for r in failures if r.get("status") == "numeric_fail" and r.get("first_violation")), None)
    if not public:
        return None
    lines = log.splitlines()
    warnings = {}
    for index, line in enumerate(lines):
        match = WARNING.search(line)
        if not match:
            continue
        buffer, indices, axes_text = match.group("buffer", "indices", "axes")
        axes = tuple(s.strip() for s in axes_text.split(",") if s.strip())
        if not axes or not all(a.isidentifier() for a in axes):
            continue
        signature = (buffer, indices, axes)
        if signature in warnings:
            warnings[signature]["occurrences"] += 1
            continue
        if len(warnings) >= 6:
            continue
        values = {}
        for following in lines[index+1:index+25]:
            value = VALUE.fullmatch(following)
            if not value:
                break
            values[value[1]] = int(value[2])
        warnings[signature] = dict(buffer=buffer, compiler_indices=indices, compiler_axes=list(axes),
                                   example=values, occurrences=1)
    if not warnings:
        return None
    sites = write_sites(files)
    for row in warnings.values():
        row["possible_source_writes"] = [s for s in sites if s["buffer"] == row["buffer"]
                                         and set(row["compiler_axes"]).issubset(s["axes"])][:6]
    return dict(warnings=list(warnings.values()), case_id=public.get("case_id"),
                first_violation=public["first_violation"],
                source_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n,s in files.items()},
                interpretation="Verifier examples refer to logical parallel iterations. Source sites are name/scope matches. "
                               "The public numerical failure is observed separately; the compiler log may cover several shapes. "
                               "Inspect accumulator ownership and verify your edit against all shapes.")
