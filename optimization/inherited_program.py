"""Replay composable per-geometry edits from one immutable G0, with a single dispatcher."""
import ast
import difflib
import math
from dataclasses import dataclass

from optimization import inherited_rows
from optimization.grid_edit import verified_expression
from optimization.candidates import encode_unified_diff
from optimization.shape_program import MATRIX

TILES = ((32, 64), (64, 32), (64, 64), (64, 128), (128, 64), (128, 128))


@dataclass(frozen=True)
class Mapping:
    bm: int
    bn: int
    bk: int
    threads: int
    load: str

    @property
    def name(self):
        return f"mm{self.bm}x{self.bn}x{self.bk}_{self.threads}_{self.load}"

    def resources(self, dims, fused):
        m, n, k = dims
        grid = math.ceil(m / self.bm) * math.ceil(n / self.bn)
        work = grid * self.bm * self.bn * math.ceil(k / self.bk) * self.bk
        # Lower bound only. The compiler can add padding or scratch.
        size = 4 if fused else 2
        stages = {"direct": 0, "lds": 1, "pipe": 2, "peel": 0}[self.load]
        return dict(blocks=grid, waves=self.threads//64, padding=round(work/(m*n*k)-1, 4),
                    lds_bytes=stages * size * self.bk * (self.bm + self.bn))

    def allowed(self, dims, fused):
        return (self.threads in (128, 256) and (self.bm, self.bn) in TILES
                and self.bk in (16, 32, 64) and self.load in ("direct", "lds", "pipe", "peel")
                and (self.load != "peel" or (dims[2] > self.bk and dims[2] % self.bk == 1))
                and (min(self.bm, self.bn) >= 64 or self.threads == 128)
                and self.resources(dims, fused)["lds_bytes"] < 65536)


def mapping(name):
    tile, threads, load = name.partition("@")[0].split("_")
    return Mapping(*map(int, tile.removeprefix("mm").split("x")), int(threads), load)


def canonical(task, name):
    if task in MATRIX and name != "G0" and "_" not in name:
        return name + "_256_direct"
    return name


def matrix_helper(fused, mode, tail):
    """Emit explicit zero fill for partial tiles and keep the fused C and D roundings."""
    dtype = "float32" if fused else "float16"
    op = ("__builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32" if fused
          else "__builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16")
    bias = 'Bias:T.Tensor((n,), "float16"), ' if fused else ""
    epi = '''d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[bx*bn+j]))
v = T.Cast("float32", d)
Y[by*bm+i,bx*bn+j] = T.Cast("float16", v/(T.float32(1)+T.exp(-v)))''' if fused else "Y[by*bm+i,bx*bn+j] = c"
    loop = "T.Pipelined(steps, num_stages=2)" if mode == "pipe" else "T.serial(steps)"
    alloc = "alloc_fragment" if mode in ("direct", "peel") else "alloc_shared"
    copy = '''T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)'''
    if tail and mode != "peel":
        copy = f'''for u,vv in T.Parallel(bm,bk):
    a[u,vv] = T.if_then_else((by*bm+u < m) & (ko*bk+vv < k), T.Cast("{dtype}", A[by*bm+u,ko*bk+vv]), T.Cast("{dtype}",0))
for u,vv in T.Parallel(bk,bn):
    b[u,vv] = T.if_then_else((ko*bk+u < k) & (bx*bn+vv < n), T.Cast("{dtype}", B[ko*bk+u,bx*bn+vv]), T.Cast("{dtype}",0))'''
    from textwrap import indent
    output = 'c = T.Cast("float16",acc[i,j])\n' + epi
    if mode == "peel":
        # The aligned interior needs no masking. Only load valid M/N at the fringe.
        plain = copy
        fringe = f'''for u,vv in T.Parallel(bm,bk):
    a[u,vv] = T.if_then_else(by*bm+u < m, T.Cast("{dtype}", A[by*bm+u,ko*bk+vv]), T.Cast("{dtype}",0))
for u,vv in T.Parallel(bk,bn):
    b[u,vv] = T.if_then_else(bx*bn+vv < n, T.Cast("{dtype}", B[ko*bk+u,bx*bn+vv]), T.Cast("{dtype}",0))'''
        copy = ("if (by < m//bm) and (bx < n//bn):\n" + indent(plain, "    ")
                + "\nelse:\n" + indent(fringe, "    "))
        output = output.replace("acc[i,j]", 'acc[i,j] + T.Cast("float32", A[by*bm+i,k-1]) * T.Cast("float32", B[k-1,bx*bn+j])')
    if tail:
        output = "if by*bm+i < m and bx*bn+j < n:\n" + indent(output, "    ")
    return f'''
def _make_{mode}_{int(tail)}(m, n, k, bm, bn, bk, nt):
    import tilelang
    import tilelang.language as T
    steps = {"k//bk" if mode == "peel" else "(k+bk-1)//bk"}
    @T.prim_func
    def mapped(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
               {bias}Y:T.Tensor((m,n),"float16")):
        with T.Kernel((n+bn-1)//bn, (m+bm-1)//bm, threads=nt) as (bx, by):
            T.import_source("#define {op}\\n")
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
            for ko in {loop}:
                a = T.{alloc}((bm,bk),"{dtype}")
                b = T.{alloc}((bk,bn),"{dtype}")
{indent(copy, ' '*16)}
                T.gemm(a,b,acc)
            for i,j in T.Parallel(bm,bn):
{indent(output, ' '*16)}
    return tilelang.compile(mapped,target={{"kind":"hcu","mcpu":"gfx936"}})
'''


def matrix_source(source, task, routes):
    fused = task == "matmul_bias_silu_v1"
    if source.count("def build(") != 1 or "_scalar_parent" in source:
        raise ValueError("requires original build")
    helpers, dispatch = {}, []
    for dims, action in sorted(routes.items()):
        cfg = mapping(action)
        base,sep,expr = action.partition("@")
        if cfg.name != base or not cfg.allowed(dims, fused):
            raise ValueError("illegal matrix program")
        tail = any(d % t for d, t in zip(dims, (cfg.bm, cfg.bn, cfg.bk)))
        name = f"_make_{cfg.load}_{int(tail)}"
        body = matrix_helper(fused, cfg.load, tail)
        if sep:
            if tail:
                raise ValueError("grid edits require aligned tiles")
            expr = verified_expression(expr,dims[1]//cfg.bn,dims[0]//cfg.bm)
            old = name
            name += "_edit_" + str(len(dispatch))
            body = body.replace("def "+old+"(", "def "+name+"(")
            body = body.replace("as (bx, by):", "as (x, by):\n            y = by\n            nx = n//bn\n            bx = "+expr)
        helpers[name] = body
        dispatch.append(f"    if (m,n,k) == {dims!r}:\n"
                        f"        return {name}(m,n,k,{cfg.bm},{cfg.bn},{cfg.bk},{cfg.threads})")
    return (source.replace("def build(", "def _scalar_parent(", 1).rstrip() + "\n"
            + "".join(helpers[k] for k in sorted(helpers))
            + "\ndef build(m,n,k,*,block=256,threads=128):\n" + "\n".join(dispatch)
            + "\n    return _scalar_parent(m,n,k,block=block,threads=threads)\n")


def build(trial, mapping_by_id):
    routes = {tuple(trial.dims[k]): v for k,v in mapping_by_id.items() if v != "G0"}
    if not routes:
        return trial.g0
    entry = trial.parent.manifest["entry"]
    src = trial.parent.files[entry].decode()
    if trial.task in MATRIX:
        child = matrix_source(src, trial.task, routes)
    else:
        child = inherited_rows.source(src, trial.task, routes)
    ast.parse(child)
    diff = difflib.unified_diff(src.splitlines(True), child.splitlines(True),
                                fromfile="a/"+entry, tofile="b/"+entry)
    return trial.store.apply(trial.task, trial.g0, encode_unified_diff(diff),
                             shape_spec=trial.base["shape_spec"]).id
