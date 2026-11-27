"""Residual and RMS normalization with three explicit intermediate lifetimes."""
import torch
import tilelang
import tilelang.language as T

STRATEGY = "retain"


def build(m, n, *, block=256, threads=128):
    width = max(threads, 1 << (n - 1).bit_length())
    strategy = STRATEGY
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    target = {"kind": "hcu", "mcpu": arch}

    @T.prim_func
    def materialize(X: T.Tensor((m, n), "float16"), R: T.Tensor((m, n), "float16"),
                    U: T.Tensor((m, n), "float16")):
        with T.Kernel(m, T.ceildiv(n, block), threads=threads) as (row, tile):
            for lane in T.Parallel(block):
                i = tile * block + lane
                if i < n:
                    U[row, i] = T.Cast("float16", T.Cast("float32", X[row, i]) + T.Cast("float32", R[row, i]))

    @T.prim_func
    def normalize(U: T.Tensor((m, n), "float16"), G: T.Tensor((n,), "float16"),
                  Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, threads=threads) as row:
            values = T.alloc_fragment((width,), "float32")
            squared = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(width):
                values[i] = T.if_then_else(i < n, T.Cast("float32", U[row, i]), T.float32(0))
                squared[i] = values[i] * values[i]
            T.reduce_sum(squared, total, dim=0)
            for i in T.Parallel(width):
                if i < n:
                    Y[row, i] = T.Cast("float16", values[i] * T.rsqrt(total[0] / n + T.float32(1e-5))
                                       * T.Cast("float32", G[i]))

    @T.prim_func
    def fused(X: T.Tensor((m, n), "float16"), R: T.Tensor((m, n), "float16"),
              G: T.Tensor((n,), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, threads=threads) as row:
            retained = T.alloc_fragment((width,), "float16")
            squared = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(width):
                if i < n:
                    u = T.Cast("float16", T.Cast("float32", X[row, i]) + T.Cast("float32", R[row, i]))
                    v = T.Cast("float32", u)
                    if strategy == "retain":
                        retained[i] = u
                    squared[i] = v * v
                else:
                    squared[i] = T.float32(0)
            T.reduce_sum(squared, total, dim=0)
            for i in T.Parallel(width):
                if i < n:
                    if strategy == "retain":
                        Y[row, i] = T.Cast("float16", T.Cast("float32", retained[i]) *
                                           T.rsqrt(total[0] / n + T.float32(1e-5)) * T.Cast("float32", G[i]))
                    else:
                        u = T.Cast("float16", T.Cast("float32", X[row, i]) + T.Cast("float32", R[row, i]))
                        Y[row, i] = T.Cast("float16", T.Cast("float32", u) *
                                           T.rsqrt(total[0] / n + T.float32(1e-5)) * T.Cast("float32", G[i]))

    if strategy in ("retain", "recompute"):
        return tilelang.compile(fused, target=target)
    if strategy != "writeback":
        raise ValueError("unsupported residual strategy")
    prepare = tilelang.compile(materialize, target=target)
    finish = tilelang.compile(normalize, target=target)

    def call(x, residual, gamma, output):
        intermediate = torch.empty_like(x)
        prepare(x, residual, intermediate)
        finish(intermediate, gamma, output)

    call.get_kernel_source = lambda: prepare.get_kernel_source() + "\n" + finish.get_kernel_source()
    return call
