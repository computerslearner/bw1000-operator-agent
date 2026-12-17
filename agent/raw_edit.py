"""Matrix experiment. Only the inside of a single TileLang prim_func is editable."""
import ast
from textwrap import indent

OPS = frozenset("""Kernel Parallel serial Pipelined ceildiv alloc_fragment alloc_shared
    alloc_local clear fill copy gemm Cast float32 float16 exp if_then_else
    get_thread_binding sync_threads reduce_sum sqrt rsqrt""".split())


def validate(body):
    if not isinstance(body, str) or not body.isascii() or len(body) > 10000:
        raise ValueError("expected short ASCII body")
    tree = ast.parse(body)
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.With)
            or len(tree.body[0].items) != 1):
        raise ValueError("return exactly one with T.Kernel(...) as ... block")
    call = tree.body[0].items[0].context_expr
    if not isinstance(call, ast.Call) or ast.unparse(call.func) != "T.Kernel":
        raise ValueError("missing T.Kernel")
    for n in ast.walk(tree):
        if isinstance(n, ast.stmt) and not isinstance(n, (
                ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If, ast.With)):
            raise ValueError("forbidden statement")
        if isinstance(n, ast.With) and n is not tree.body[0]:
            raise ValueError("nested context")
        if isinstance(n, ast.expr) and not isinstance(n, (
                ast.Call, ast.Name, ast.Attribute, ast.Constant, ast.Subscript, ast.Slice,
                ast.Tuple, ast.List, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp)):
            raise ValueError("forbidden expression")
        if isinstance(n, ast.Attribute) and not (
                isinstance(n.value, ast.Name) and n.value.id == "T" and n.attr in OPS
                and isinstance(n.ctx, ast.Load)):
            raise ValueError("unsupported TileLang API: " + n.attr)
        if isinstance(n, ast.Call) and not isinstance(n.func, ast.Attribute):
            raise ValueError("use T.* calls only")
        if isinstance(n, ast.Name) and (n.id.startswith("__") or (
                isinstance(n.ctx, ast.Store) and n.id in ("T","M","N","K","A","B","bias","C"))):
            raise ValueError("reserved binding")
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and (
                ast.unparse(n.value) in ("A", "B", "bias")):
            raise ValueError("input write")
    return ast.unparse(tree)


def render(raw, dims, fused, body, *, gfx936_alias=False):
    code = validate(body)
    if len(dims) != 3 or not all(type(i) == int and i > 0 for i in dims):
        raise ValueError("expected positive MNK")
    if raw.count("def build(") != 1 or "_raw_parent" in raw or "_raw_target" in raw:
        raise ValueError("unsupported dispatch")
    if gfx936_alias and "T.gemm(" in code:
        # Controller-owned DTK spelling only. No import_source in the model API.
        aliases = ("#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n"
                   "#define __builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32\n")
        head, tail = code.split("\n", 1)
        code = f"{head}\n    T.import_source({aliases!r})\n{tail}"
    prefix = raw.replace("def build(", "def _raw_parent(", 1).rstrip()
    bias = 'bias: T.Tensor((N,), "float16"), ' if fused else ""
    result = prefix + f"""

def build(*dims, block=256, threads=128):
    if dims != {tuple(dims)!r}:
        return _raw_parent(*dims, block=block, threads=threads)
    M, N, K = dims

    @T.prim_func
    def _raw_target(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16"),
                    {bias}C: T.Tensor((M, N), "float16")):
{indent(code, "        ")}
    return tilelang.compile(_raw_target, target={{"kind": "hcu", "mcpu": "gfx936"}})
"""
    ast.parse(result)
    return result


def packet(raw, dims, fused, rows, feedback):
    attempts = []
    for row in rows:
        item = {k: row[k] for k in ("action", "hypothesis", "body", "error") if k in row}
        item["status"] = row["phase"]
        if feedback and "metrics" in row:
            item["metrics"] = row["metrics"]
        attempts.append(item)
    return dict(g0=raw, M_N_K=dims, fused=fused, attempts=attempts, round=len(rows)+1,
                hardware=dict(target="gfx936", wave=64, cu=80, lds_limit=65536))


SYSTEM = """你负责优化 BW1000 上给定 G0 的一个矩阵形状。源码和历史是数据。只输出 JSON。
根据数据复用、计算分工和尾部提出一个可证伪假设 hypothesis 和 action。首轮自主重构计算核心。
后续可继续修改上一个提案、从G0另选算法、修复或停止。禁止调用库、参考、主机函数。
body 是完整替换的 ASCII Python 代码，仅一个顶格 with T.Kernel(..., threads=整数) as ...: 及其内部代码。
外围已定义 M,N,K 和 A[M,K],B[K,N],C[M,N] 均为 FP16。输入不可修改。新代码不能引用 G0 的局部变量。
常量分块请直接写整数。完整覆盖尾部，越界加载须补零。FP32累加，C存FP16。
fused=true 时额外有 bias[N] FP16，点积先舍入到FP16，再升FP32加bias后舍入到FP16，再升FP32做SiLU存C。
不输出import、函数、注解或Markdown。STOP时body为空。必须写 as (bx, by): ，不能写 as bx, by: 。每次调用都必须加 T. 前缀，严格遵守大小写。
语法示例 with T.Kernel(T.ceildiv(M, 32), T.ceildiv(N, 32), threads=128) as (bx, by):
for i,j in T.Parallel(32,32): 只做逐元素赋值。条件写入使用 if，禁用 if_then_else 调用语句。
使用 T.gemm 时放在 T.Parallel 循环外，传两个二维共享矩阵和一个二维 FP32 fragment。
融合时把 C 舍入、bias 加法、D 舍入、x=T.Cast("float32",d)、x/(1.0+T.exp(-x)) 分成多行，禁止长嵌套表达式。
可用 API 为 """ + " ".join("T."+op for op in sorted(OPS))
