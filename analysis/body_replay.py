"""Replay small public counterexamples without importing or executing candidate Python."""
import ast
import json
import operator
from pathlib import Path

import numpy as np

from optimization.body_edit import route, validate

BINARY={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
        ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}


def check_dispatch(anchor,source,shapes,target):
    """Prove the wrapper binds one registered case and preserves the old dispatcher."""
    functions={f.name:f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef)}
    entry=functions["build"]
    branch,fallback=entry.body
    if (not isinstance(branch,ast.If) or branch.orelse or len(branch.body)!=1
            or ast.unparse(branch.test)!="dims == "+repr(tuple(shapes[target]))
            or ast.unparse(fallback)!="return _body_fallback(*dims, block=block, threads=threads)"):
        raise ValueError("unexpected specialization dispatch")
    if route(source,shapes[target])["function"]!="_body_variant":
        raise ValueError("target misses edited function")
    base=source.split("def _body_variant(",1)[0].rstrip()
    if base!=anchor.replace("def build(","def _body_fallback(",1).rstrip():
        raise ValueError("changed fallback")
    return {k:("_body_variant" if k==target else route(anchor,dims)["function"])
            for k,dims in shapes.items()}


def layer_probe(body,pattern="alternating_sign"):
    """Interpret the straight-line, full-row subset on one alternating-sign row."""
    tree=ast.parse(validate(body,False))
    n=8192
    pairs={"alternating_sign":(-1.,1.),"near_constant":(1.,1.+2**-10),
           "cancellation":(-64.,64.+2**-4)}
    x=np.tile(np.array(pairs[pattern],dtype=np.float16),n//2)[None,:]
    centered=x.astype(np.float32)-x.mean(dtype=np.float32)
    expected=(centered/np.sqrt(np.mean(centered*centered)+np.float32(1.e-5))).astype(np.float16)
    y=np.full_like(x,np.nan)
    env=dict(X=x,Y=y,N=n,M=2048,row=0,Gamma=np.ones(n,np.float16),Beta=np.zeros(n,np.float16))
    def value(node):
        if isinstance(node,ast.Name):
            return env[node.id]
        if isinstance(node,ast.Constant):
            return node.value
        if isinstance(node,ast.Tuple):
            return tuple(value(a) for a in node.elts)
        if isinstance(node,ast.BinOp):
            return BINARY[type(node.op)](value(node.left),value(node.right))
        if isinstance(node,ast.Subscript):
            return value(node.value)[value(node.slice)]
        if isinstance(node,ast.Call):
            op=node.func.attr
            args=[value(arg) for arg in node.args]
            if op in ("float32","float16","int32") and len(args)==1:
                return np.asarray(args[0],dtype=op)
            if op=="Cast":
                return np.asarray(args[1],dtype=args[0])
            if op in ("alloc_fragment","alloc_shared"):
                if args[0] not in ((1,),(n,)):
                    raise ValueError("unhandled storage")
                return np.full(args[0],np.nan,dtype=args[1])
            if op in ("rsqrt","sqrt"):
                v=np.sqrt(args[0])
                return 1/v if op=="rsqrt" else v
            if op=="fill":
                args[0].fill(args[1])
                return
            if op=="reduce_sum" and args[0].shape==(n,) and args[1].shape==(1,):
                if {a.arg:value(a.value) for a in node.keywords}!=dict(dim=0,clear=True):
                    raise ValueError("unsupported reduction")
                args[1][0]=np.sum(args[0],dtype=np.float32)
                return
        raise ValueError("unsupported expression")
    def apply(stmts,parallel=False):
        for node in stmts:
            if isinstance(node,ast.Assign):
                dst=node.targets[0]
                if isinstance(dst,ast.Name):
                    env[dst.id]=value(node.value)
                else:
                    value(dst.value)[value(dst.slice)]=value(node.value)
            elif isinstance(node,ast.Expr):
                value(node.value)
            elif (parallel and isinstance(node,ast.If) and isinstance(node.test,ast.Compare)
                    and isinstance(node.test.left,ast.Name)
                    and ast.unparse(node.test)==node.test.left.id+" < N"
                    and np.array_equal(env.get(node.test.left.id),np.arange(n))):
                apply(node.body,True)
            elif isinstance(node,ast.For) and not parallel and ast.unparse(node.iter)=="T.Parallel(N)":
                env[node.target.id]=np.arange(n)
                apply(node.body,True)
            else:
                raise ValueError("unsupported statement")
    apply(tree.body)
    return dict(pattern=pattern,n=n,expected=expected[0,:2].tolist(),
                observed=[float(z) if np.isfinite(z) else None for z in y[0,:2]],
                exact=bool(np.array_equal(y,expected)))


def matrix_probe(key, body, tile=None, dims=None):
    """Check the registered loop counts and detect shifted origins of masked blocks."""
    tree=ast.parse(validate(body,True))
    tail=key in ("tail","fused-tail")
    bm,bn,bk=tile or ((32,64,32) if tail else (128,128,16))
    m,n,k=dims or ((257,1025,513) if tail else (4096,512,4096))
    steps=k//bk
    loops=[n for n in ast.walk(tree) if isinstance(n,ast.For)
           and n.iter.func.attr in ("serial","Pipelined")
           and any(isinstance(child,ast.Call) and child.func.attr=="gemm"
                   for child in ast.walk(n))]
    spans=[]
    for loop in loops:
        if len(loop.iter.args)!=1:
            return dict(status="unsupported")
        count={"steps":steps,"steps - 1":steps-1}.get(ast.unparse(loop.iter.args[0]))
        if count is None:
            return dict(status="unsupported")
        spans.append(count*bk)
    if not spans:
        return dict(status="unsupported")
    result=dict(expected_main_k=steps*bk,loop_spans=spans,
                status="coverage_only" if all(v==steps*bk for v in spans) else "inspect")
    if tail:
        # Follow aliases in lexical order within each branch. At the one-element
        # fringe the first lane must still address (m-1,n-1).
        bad = set()
        origins = {"T.min(by * bm, m - bm)": "A", "T.min(bx * bn, n - bn)": "B"}
        def visit(stmts, aliases):
            for stmt in stmts:
                if isinstance(stmt, (ast.For, ast.If)):
                    visit(stmt.body, aliases.copy())
                    visit(stmt.orelse, aliases.copy())
                elif isinstance(stmt, ast.Assign):
                    expr = stmt.value
                    for sub in ast.walk(expr):
                        if not isinstance(sub, ast.Subscript) or not isinstance(sub.slice,ast.Tuple):
                            continue
                        name = ast.unparse(sub.value)
                        if name in ("A","B") and len(sub.slice.elts)==2:
                            index = sub.slice.elts[int(name=="B")]
                            if name in shifted(index, aliases):
                                bad.add(name)
                    if isinstance(stmt.targets[0],ast.Name):
                        aliases[stmt.targets[0].id] = shifted(expr, aliases)
        def shifted(expr, aliases):
            if isinstance(expr,ast.Name):
                return aliases.get(expr.id,set())
            if isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Add):
                return shifted(expr.left,aliases) | shifted(expr.right,aliases)
            return {origins[ast.unparse(expr)]} if ast.unparse(expr) in origins else set()
        visit(tree.body,{})
        if bad and m%bm==n%bn==1:
            result.update(status="shifted_origin",expected_corner=[m-1,n-1],
                          actual_corner=[m-bm if "A" in bad else m-1,n-bn if "B" in bad else n-1])
    return result


def counterexample(key, body, tile=None, dims=None):
    if key=="layer":
        try:
            result=layer_probe(body)
        except (ValueError,KeyError,IndexError,TypeError,AttributeError,SyntaxError,ArithmeticError):
            return None
        if not result["exact"]:
            return ("Alternating FP16 [-1,+1] with Gamma=1 Beta=0 expected [-1,+1], got "
                    +str(result["observed"])+". Check that variance reduces squared centered "
                    "values and output uses the unsquared centered numerator.")
    else:
        probe=matrix_probe(key,body,tile,dims)
        if probe["status"]=="shifted_origin":
            r,c=probe["actual_corner"]
            return (f"Check bottom right output {probe['expected_corner']}: shifted origin "
                    f"A row {r}, B column {c}. Clamp after adding the lane.")
    return None


def replay(root):
    rows=[]
    for path in sorted(root.glob("*/*/turn-*/prepared.json")):
        record=json.loads(path.read_bytes())
        row=dict(path=path.relative_to(root).as_posix(),candidate=record.get("candidate"),
                 rejection=record.get("error"))
        key=path.relative_to(root).parts[0]
        if "proposal" in record:
            try:
                body=record["proposal"]["body"]
                row["probe"]=layer_probe(body) if key=="layer" else matrix_probe(key,body)
            except (ValueError,KeyError,IndexError,TypeError,AttributeError, SyntaxError):
                row["probe"]=dict(status="unsupported")
        rows.append(row)
    return rows


if __name__=="__main__":
    import sys
    print(json.dumps(replay(Path(sys.argv[1])),allow_nan=False,indent=2))
