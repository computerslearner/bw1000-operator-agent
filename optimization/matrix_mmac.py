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
    # Long-K wide and tall GEMMs benefit from asymmetric output tiles.  They
    # reduce the grid along the large output axis without the register
    # pressure of a 256x256 fragment.  The fused family overrides this route
    # with fused_tiles() because its FP32 accumulator plus SiLU epilogue needs
    # the smaller register-safe tile.
    if k >= 4096 and min(m, n) >= 512 and m % 128 == 0 and n % 128 == 0:
        if n >= 2 * m:
            return 128, 256, 32
        if m >= 2 * n:
            return 256, 128, 32
        return 128, 128, 32
    if n >= 4*m and not n % 128:
        return 64, 128, 32
    if m >= 4*n and not m % 128:
        return 128, 64, 32
    return 64, 64, 32


def fused_tiles(m, n, k):
    """Keep fused FP32-MMAC routes within the device's register-safe tile."""
    if min(m, n) < 64 or m % 64 or n % 64 or k < 32 or k % 32:
        return None
    if m * n <= 64 * 64 and k <= 64:
        return None
    if m >= 1024 and n >= 1024 and k >= 1024 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    if k >= 4096 and min(m, n) >= 512 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    if n >= 4 * m and not n % 128:
        return 64, 128, 32
    if m >= 4 * n and not m % 128:
        return 128, 64, 32
    return 64, 64, 32


def tail_tiles(m, n, k):
    """Choose an MMAC tile for a padded fringe path.

    The regular route requires exact divisibility because it uses region
    copies.  The tail route uses zero-filled element loads and therefore can
    cover the registered M04 witness with ceil-divided grid dimensions.
    """
    if min(m, n) < 64 or k < 32:
        return None
    if m * n <= 64 * 64 and k <= 64:
        return None
    if k >= 4096 and min(m, n) >= 512:
        return 128, 128, 32
    if n >= 4 * m:
        return 64, 128, 32
    if m >= 4 * n:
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
    tail_epilogue = "\n".join(line.strip() for line in epilogue.splitlines())
    tail_epilogue = tail_epilogue.replace("\n", "\n                        ")
    import inspect
    policy_source = fused_tiles if fused else tiles
    policy = inspect.getsource(policy_source).replace(
        f"def {policy_source.__name__}(", "def _mmac_tiles(")
    tail_policy = inspect.getsource(tail_tiles).replace("def tail_tiles(", "def _mmac_tail_tiles(")
    if routes is not None:
        for dims, tile in routes.items():
            if (len(dims) != 3 or len(tile) != 3
                    or any(type(v) is not int or v <= 0 for v in (*dims, *tile))
                    or any(d % t for d, t in zip(dims, tile))
                    or tile[:2] not in ((64, 64), (64, 128), (128, 64),
                                        (128, 128), (128, 256), (256, 128))
                    or tile[2] not in (16, 32, 64)):
                raise ValueError("invalid aligned MMAC route")
        policy = f"def _mmac_tiles(m,n,k):\n    return {dict(sorted(routes.items()))!r}.get((m,n,k))\n"
    # FP16 input MMAC can change the last bit before the two fused roundings.
    # Fused FP16 GEMM has an explicit intermediate-rounding contract.  Always
    # use the FP32 MMAC variant for this family, including the dynamic policy
    # path where routes are omitted.
    promote = fused
    scalar = "float32" if promote else "float16"
    intrinsic = ("__builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32" if promote
                 else "__builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16")
    return "".join(lines).rstrip()+"\n\n"+policy+"\n"+tail_policy+f'''
def build(m, n, k, *, block=256, threads=128):
    tile = _mmac_tiles(m,n,k)
    if tile is None:
        tail = _mmac_tail_tiles(m,n,k)
        if tail is None or all(d % t == 0 for d,t in zip((m,n,k),tail)):
            return _scalar_parent(m,n,k,block=block,threads=threads)
        bm, bn, bk = tail
        import tilelang
        import tilelang.language as T
        @T.prim_func
        def mapped_tail(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
                        {bias}Y:T.Tensor((m,n),"float16")):
            with T.Kernel(T.ceildiv(n,bn), T.ceildiv(m,bm), threads=256) as (bx, by):
                T.import_source("#define {intrinsic}\\n")
                acc = T.alloc_fragment((bm,bn),"float32")
                T.clear(acc)
                for ko in T.serial(T.ceildiv(k,bk)):
                    a = T.alloc_fragment((bm,bk),"{scalar}")
                    b = T.alloc_fragment((bk,bn),"{scalar}")
                    for u,vv in T.Parallel(bm,bk):
                        a[u,vv] = T.if_then_else((by*bm+u < m) and (ko*bk+vv < k), T.Cast("{scalar}", A[by*bm+u,ko*bk+vv]), T.Cast("{scalar}",0))
                    for u,vv in T.Parallel(bk,bn):
                        b[u,vv] = T.if_then_else((ko*bk+u < k) and (bx*bn+vv < n), T.Cast("{scalar}", B[ko*bk+u,bx*bn+vv]), T.Cast("{scalar}",0))
                    T.gemm(a,b,acc)
                for i,j in T.Parallel(bm,bn):
                    if by*bm+i < m and bx*bn+j < n:
                        c = T.Cast("float16",acc[i,j])
                        {tail_epilogue}
        return tilelang.compile(mapped_tail,target={{"kind":"hcu","mcpu":"gfx936"}})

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
