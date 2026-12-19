"""Static rule arm for generated FP16 matrix modules, independent of model credit."""
import ast
import difflib
from optimization.candidates import encode_unified_diff


def tiles(m, n, k):
    if min(m, n) < 64 or m % 64 or n % 64 or k < 32 or k % 32:
        return None
    # A single 64x64 output block with a short K lost to the generated path.
    if m * n <= 64 * 64 and k <= 64:
        return None
    # Large square GEMMs were under-filled by the 64x64 route.  The wider
    # output tile reduces the grid from 256 to 64 blocks for the registered
    # 1024^3 workload while keeping the K tile unchanged for the tested
    # accumulation contract.
    if m >= 1024 and n >= 1024 and k >= 1024 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    if n >= 4*m and not n % 128:
        return 64, 128, 32
    if m >= 4*n and not m % 128:
        return 128, 64, 32
    return 64, 64, 32


def specialize(source, task, *, routes=None):
    if task not in ("matmul_v1", "matmul_bias_silu_v1"):
        raise ValueError("matrix tasks only")
    module = ast.parse(source)
    build, = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "build"]
    if build.decorator_list or "_scalar_parent" in source:
        raise ValueError("unexpected original build")
    lines = source.splitlines(True)
    line = lines[build.lineno-1]
    if not line.startswith("def build("):
        raise ValueError("expected a top-level build")
    lines[build.lineno-1] = line.replace("def build(", "def _scalar_parent(", 1)
    fused = task == "matmul_bias_silu_v1"
    bias = 'Bias:T.Tensor((n,), "float16"), ' if fused else ""
    epilogue = '''d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[bx*bn+j]))
                v = T.Cast("float32", d)
                Y[by*bm+i,bx*bn+j] = T.Cast("float16", v/(T.float32(1)+T.exp(-v)))''' if fused else "Y[by*bm+i,bx*bn+j] = c"
    import inspect
    policy = inspect.getsource(tiles).replace("def tiles(", "def _mmac_tiles(")
    if routes is not None:
        for dims, tile in routes.items():
            if (len(dims) != 3 or len(tile) != 3
                    or any(type(v) is not int or v <= 0 for v in (*dims, *tile))
                    or any(d % t for d, t in zip(dims, tile))
                    or tile[:2] not in ((64, 64), (64, 128), (128, 64), (128, 128))
                    or tile[2] not in (16, 32, 64)):
                raise ValueError("invalid aligned MMAC route")
        policy = f"def _mmac_tiles(m,n,k):\n    return {dict(sorted(routes.items()))!r}.get((m,n,k))\n"
    # FP16 input MMAC can change the last bit before the two fused roundings.
    promote = fused and routes is not None
    scalar = "float32" if promote else "float16"
    intrinsic = ("__builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32" if promote
                 else "__builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16")
    return "".join(lines).rstrip()+"\n\n"+policy+f'''
def build(m, n, k, *, block=256, threads=128):
    tile = _mmac_tiles(m,n,k)
    if tile is None:
        return _scalar_parent(m,n,k,block=block,threads=threads)
    import tilelang
    import tilelang.language as T
    bm, bn, bk = tile
    @T.prim_func
    def mapped(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
               {bias}Y:T.Tensor((m,n),"float16")):
        with T.Kernel(n//bn, m//bm, threads=256) as (bx, by):
            T.import_source("#define {intrinsic}\\n")
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
            for ko in T.serial(k//bk):
                a = T.alloc_fragment((bm,bk),"{scalar}")
                b = T.alloc_fragment((bk,bn),"{scalar}")
                T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
                T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)
                T.gemm(a,b,acc)
            for i,j in T.Parallel(bm,bn):
                c = T.Cast("float16",acc[i,j])
                {epilogue}
    return tilelang.compile(mapped,target={{"kind":"hcu","mcpu":"gfx936"}})
'''


def materialize(store, parent, task, shape_spec=None):
    entry = parent.manifest["entry"]
    source = parent.files[entry].decode()
    child = specialize(source, task)
    ast.parse(child)
    patch = difflib.unified_diff(source.splitlines(True), child.splitlines(True),
                                 fromfile="a/"+entry, tofile="b/"+entry)
    return store.apply(task, parent.id, encode_unified_diff(patch), shape_spec=shape_spec)
