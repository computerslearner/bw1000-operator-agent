"""Early diagnostics only. Passing these checks never replaces the device gate."""
import ast
from optimization.body_edit import validate


def preflight(key, body, tile=None, dims=None):
    matrix = key != "layer"
    tree = ast.parse(validate(body, matrix))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    if matrix:
        if key in ("tail","fused-tail"):
            loops = [n for n in ast.walk(tree) if isinstance(n,ast.For)
                     and any(isinstance(c,ast.Call) and c.func.attr=="gemm" for c in ast.walk(n))]
            bk = tile[2] if tile else 32
            main = (dims[2] if dims else 513) - 1
            if loops and all(n.iter.args and ast.unparse(n.iter.args[0]) == "steps - 1"
                             for n in loops) and not any(
                    c.func.attr == "gemm" and not any(c in ast.walk(loop) for loop in loops)
                    for c in calls):
                raise ValueError(f"K coverage: steps=k//bk={main//bk} excludes the peeled item. "
                                 f"steps-1 skips [{main-bk},{main}); use all tiles.")
        if tile:
            bm, bn, bk = tile
            # Bound the ordinary disjoint A/B shared arrays. Unknown layouts
            # still need the actual compiled resource and device checks.
            shapes = {"(bm, bk)": bm*bk, "(bk, bn)": bk*bn, "(bm, bn)": bm*bn}
            stages = max([1]+[kw.value.value for c in calls if c.func.attr=="Pipelined"
                              for kw in c.keywords if kw.arg=="num_stages"
                              and isinstance(kw.value, ast.Constant) and type(kw.value.value) is int])
            shared = sum(shapes.get(ast.unparse(c.args[0]), 0) *
                         (2 if ast.unparse(c.args[1])=="'float16'" else 4)
                         for c in calls if c.func.attr=="alloc_shared" and len(c.args)==2)
            if shared*stages > 65536:
                raise ValueError("estimated LDS exceeds 64 KiB; reduce BK or stages")
        want = "float16" if key in ("tail","aligned") else "float32"
        layouts = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                op = n.value
                if op.func.attr.startswith("alloc_") and len(op.args)==2:
                    layouts[ast.unparse(n.targets[0])] = ast.unparse(op.args[1]).strip("'")
        for call in calls:
            if call.func.attr == "gemm":
                if ast.unparse(call.args[2]) != "acc":
                    raise ValueError("use the existing FP32 acc as T.gemm destination")
                for arg in call.args[:2]:
                    if layouts.get(ast.unparse(arg),want) != want:
                        raise ValueError("T.gemm requires both fragments in "+want+"; convert before gemm")
        return
    # Detect destructive overwrite of the only input cache, then reading
    # that squared buffer in the affine output, without a reload.
    squares = set()
    for n in tree.body:
        if not isinstance(n,ast.For):
            continue
        writes = [a for a in ast.walk(n) if isinstance(a,ast.Assign)
                  and isinstance(a.targets[0],ast.Subscript)]
        for a in writes:
            target = ast.unparse(a.targets[0].value)
            if target == "Y":
                used = {u.id for u in ast.walk(n) if isinstance(u,ast.Name)}
                if used & squares and "X" not in used:
                    raise ValueError("Squared variance buffer reused as numerator. For X=[-1,+1] "
                                     "repeated, Gamma=1, Beta=0, output must have opposite signs. "
                                     "Use a separate sq fragment, preserve centered values in data.")
            elif (isinstance(a.value,ast.BinOp) and isinstance(a.value.op,ast.Mult)
                  and ast.unparse(a.value.left)==ast.unparse(a.value.right)):
                squares.add(target)
            else:
                squares.discard(target)
