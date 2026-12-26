"""Specialize registered matrix routes inside an already merged release."""
import ast
import textwrap
from hashlib import sha256

from optimization.body_edit import launch, route, validate
from optimization.inherited_program import Mapping
from optimization.body_probes import preflight


def resolve(source, dims):
    """Walk only literal equality branches and our known variadic fallback."""
    functions = {n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    entry = functions["build"]
    seen = set()
    while entry.name not in seen:
        seen.add(entry.name)
        for stmt in entry.body:
            if isinstance(stmt, ast.If):
                if (stmt.orelse or len(stmt.body)!=1 or not isinstance(stmt.test,ast.Compare)
                        or len(stmt.test.ops)!=1 or not isinstance(stmt.test.ops[0],ast.Eq)
                        or ast.unparse(stmt.test.left) not in ("dims","(m, n, k)")):
                    raise ValueError("unknown dispatch")
                if tuple(dims)!=ast.literal_eval(stmt.test.comparators[0]):
                    continue
                call=stmt.body[0].value
                if not isinstance(call,ast.Call) or len(call.args) not in (5,7):
                    raise ValueError("no literal matrix specialization")
                fn=functions[call.func.id]
                info=dict(function=fn.name,call=ast.unparse(call),code=ast.get_source_segment(source,fn))
                kernel,=[n for n in ast.walk(fn) if isinstance(n,ast.With)]
                first=kernel.body[3]
                last=kernel.body[-1]
                lines=source.splitlines(keepends=True)
                info.update(body=textwrap.dedent("".join(lines[first.lineno-1:last.lineno-1])),
                            offset=first.lineno-fn.lineno,end=last.lineno-fn.lineno,
                            indent=first.col_offset)
                return info
            if isinstance(stmt,ast.Return) and ast.unparse(stmt.value)=="_body_fallback(*dims, block=block, threads=threads)":
                entry=functions["_body_fallback"]
                break
            raise ValueError("unregistered matrix route")
    raise ValueError("missing target or recursive fallback")


def specialize(source, changes):
    """Keep the existing module verbatim after higher-priority literal branches."""
    entry,=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="build"]
    if not entry.args.vararg or entry.args.vararg.arg!="dims":
        raise ValueError("requires a merged release")
    branches,helpers=[],[]
    for dims,(cfg,body) in sorted(changes.items()):
        info=resolve(source,dims)
        fused="Bias:" in info["code"]
        peel="k//bk" in info["code"] and "k-1" in info["code"]
        if (len(cfg)!=4 or any(type(x) is not int for x in cfg)
                or not Mapping(*cfg,"peel" if peel else "direct").allowed(dims,fused)
                or (not peel and any(d%b for d,b in zip(dims,cfg[:3])))):
            raise ValueError("incompatible tile")
        code=info["code"]
        if body is not None:
            body=validate(body,True)
            key=("fused-tail" if fused else "tail") if peel else ("tall" if fused else "aligned")
            preflight(key,body,cfg[:3],dims)
            lines=code.splitlines(keepends=True)
            lines[info["offset"]:info["end"]]=[textwrap.indent(body," "*info["indent"])+"\n"]
            code="".join(lines)
        name="_branch_"+sha256(repr((dims,cfg,code)).encode()).hexdigest()[:16]
        if name in source:
            raise ValueError("duplicate specialization")
        helpers.append(code.replace("def "+info["function"]+"(","def "+name+"(",1))
        branches.append(f"    if dims == {dims!r}:\n        return {name}(*dims, {', '.join(map(str,cfg))})\n")
    lines=source.splitlines(True)
    lines.insert(entry.body[0].lineno-1,"".join(branches))
    lines.insert(entry.lineno-1,"\n\n".join(helpers)+"\n\n")
    merged="".join(lines)
    for dims,(cfg,_) in changes.items():
        if launch(route(merged,dims))!=list(cfg):
            raise ValueError("target launch mismatch")
    return merged
