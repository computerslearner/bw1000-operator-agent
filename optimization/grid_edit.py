"""Check a model-written tile-column expression without executing model Python."""
import ast
import operator

OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Mod:operator.mod,
       ast.FloorDiv:operator.floordiv}


def verified_expression(text, nx, ny):
    if (not isinstance(text,str) or len(text)>64 or not text.isascii()
            or nx <= 0 or ny <= 0 or nx*ny > 65536):
        raise ValueError("invalid grid expression")
    try:
        expr = ast.parse(text.strip(),mode="eval").body
    except (SyntaxError,ValueError) as exc:
        raise ValueError("malformed expression") from exc
    if sum(1 for _ in ast.walk(expr)) > 32:
        raise ValueError("expression too large")

    def evaluate(node, x, y):
        if isinstance(node,ast.Constant) and type(node.value) is int and 0 <= node.value <= 256:
            return node.value
        if isinstance(node,ast.Name) and node.id in {"x","y","nx"}:
            return {"x":x,"y":y,"nx":nx}[node.id]
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            a,b = evaluate(node.left,x,y),evaluate(node.right,x,y)
            if isinstance(node.op,(ast.Mod,ast.FloorDiv)) and b == 0:
                raise ValueError("zero divisor")
            v = OPS[type(node.op)](a,b)
            if 0 <= v < 2**31:
                return v
        raise ValueError("unsafe index")

    changed = False
    for y in range(ny):
        values = [evaluate(expr,x,y) for x in range(nx)]
        if sorted(values) != list(range(nx)):
            raise ValueError("not a permutation")
        changed |= values != list(range(nx))
    if not changed:
        raise ValueError("identity map")
    return ast.unparse(expr)
