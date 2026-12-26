"""Alternative row-parallel programs. The old builders are preserved as fallbacks."""
from optimization.reduce_variants import DUAL, PACKED
from optimization.shape_program import POINT, actions, specialize


def options(task, dims):
    prior = list(actions(task, dims))
    if task in POINT:
        return prior
    m,n = dims
    if task == "reduce_sum_v1":
        variants = (["dual128","dual256","packed128"] if n%2048==0 else
                    ["packed128"] if n%1024==0 else [])
    else:
        variants = [f"group{rows}x{lanes}" for rows, lanes in
                    ((2,64),(4,64),(2,128),(2,256)) if m%rows==0 and n%lanes==0 and n<=lanes*16]
    return variants+prior


def grouped(task):
    soft = task == "softmax_v1"
    layer = task == "layernorm_compat_v1"
    residual = task == "residual_rmsnorm_v1"
    inputs = 'R:T.Tensor((M,N),"float16"), ' if residual else ""
    if not soft:
        inputs += 'G:T.Tensor((N,),"float16"), '
    if layer:
        inputs += 'B:T.Tensor((N,),"float16"), '
    value = 'T.Cast("float32",X[bx*rows+i,j])'
    if residual:
        value = f'T.Cast("float32",T.Cast("float16",{value}+T.Cast("float32",R[bx*rows+i,j])))'
    center = """
            T.reduce_sum(data, stat, dim=1, clear=True)
            for i,j in T.Parallel(rows,N):
                data[i,j] = data[i,j] - stat[i]/T.float32(N)
""" if layer else ""
    stats = """
            T.reduce_max(data, stat, dim=1, clear=True)
            for i,j in T.Parallel(rows,N):
                data[i,j] = T.exp(data[i,j] - stat[i])
            T.reduce_sum(data, total, dim=1, clear=True)
""" if soft else center + """
            sq = T.alloc_fragment((rows,N),"float32")
            for i,j in T.Parallel(rows,N):
                sq[i,j] = data[i,j] * data[i,j]
            T.reduce_sum(sq, total, dim=1, clear=True)
"""
    expr = ('data[i,j] / total[i]' if soft else
            'data[i,j] * T.rsqrt(total[i]/T.float32(N) + T.float32(1e-5)) * T.Cast("float32",G[j])')
    if layer:
        expr += ' + T.Cast("float32",B[j])'
    return f'''
def _grouped(M,N,rows,lanes):
    @T.prim_func
    def multi(X:T.Tensor((M,N),"float16"), {inputs}Y:T.Tensor((M,N),"float16")):
        with T.Kernel(M//rows, threads=rows*lanes) as bx:
            data = T.alloc_fragment((rows,N),"float32")
            stat = T.alloc_fragment((rows,),"float32")
            total = T.alloc_fragment((rows,),"float32")
            for i,j in T.Parallel(rows,N):
                data[i,j] = {value}
{stats}
            for i,j in T.Parallel(rows,N):
                Y[bx*rows+i,j] = T.Cast("float16",{expr})
    return multi
'''


def source(original, task, routes):
    old, additional = {}, {}
    for shape, name in routes.items():
        if name not in options(task,shape):
            raise ValueError("invalid row program")
        (old if name in actions(task,shape) else additional)[shape] = name
    if not additional:
        return specialize(original,task,old)
    if old:
        base = specialize(original,task,old)
    else:
        base = (original.replace("def build(", "def _base_build(",1)
                + "\ndef build(*dims, block=256, threads=128):\n"
                + "    return _base_build(*dims, block=block, threads=threads)\n")
    before, after = base.split("def build(*dims, block=256, threads=128):\n")
    helpers = (PACKED + DUAL + DUAL.replace("_dual(", "_dual256(").replace("threads=128","threads=256")
               if task=="reduce_sum_v1" else grouped(task))
    lines = [before,helpers,"def build(*dims, block=256, threads=128):"]
    for dims,name in sorted(additional.items()):
        if name.startswith("group"):
            rows,lanes = name[5:].split("x")
            func = f"_grouped(*dims,{rows},{lanes})"
        else:
            func = {"packed128":"_packed","dual128":"_dual","dual256":"_dual256"}[name]+"(*dims)"
        lines.extend([f"    if dims == {dims!r}:",
                      f'        return tilelang.compile({func},target={{"kind":"hcu","mcpu":"gfx936"}})'])
    return "\n".join([*lines,after])
