"""MatMul with separate, partially fused, or fully fused FP16 epilogues."""
import torch
import tilelang
import tilelang.language as T


STRATEGY = "full"


def build(m, n, k, *, block=256, threads=128):
    strategy = STRATEGY
    tile_m = 16
    tile_n = 16
    tile_k = 16

    @T.prim_func
    def main(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
             Bias: T.Tensor((n,), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(m, tile_m), T.ceildiv(n, tile_n), threads=threads) as (bm, bn):
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            accum = T.alloc_fragment((tile_m, tile_n), "float32")
            T.clear(accum)
            for bk in T.serial(T.ceildiv(k, tile_k)):
                for i, j in T.Parallel(tile_m, tile_k):
                    mi, ki = bm * tile_m + i, bk * tile_k + j
                    left[i, j] = T.if_then_else(mi < m and ki < k, A[mi, ki], T.Cast("float16", 0))
                for i, j in T.Parallel(tile_k, tile_n):
                    ki, ni = bk * tile_k + i, bn * tile_n + j
                    right[i, j] = T.if_then_else(ki < k and ni < n, B[ki, ni], T.Cast("float16", 0))
                for v in T.serial(tile_k):
                    for i, j in T.Parallel(tile_m, tile_n):
                        accum[i, j] += T.Cast("float32", left[i, v]) * T.Cast("float32", right[v, j])
            for i, j in T.Parallel(tile_m, tile_n):
                mi, ni = bm * tile_m + i, bn * tile_n + j
                if mi < m and ni < n:
                    c = T.Cast("float16", accum[i, j])
                    if strategy == "separate":
                        C[mi, ni] = c
                    else:
                        d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[ni]))
                        if strategy == "partial":
                            C[mi, ni] = d
                        else:
                            value = T.Cast("float32", d)
                            C[mi, ni] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))


    @T.prim_func
    def add_bias(C: T.Tensor((m, n), "float16"), Bias: T.Tensor((n,), "float16"),
                 D: T.Tensor((m, n), "float16")):
        with T.Kernel(m, T.ceildiv(n, block), threads=threads) as (row, tile):
            for lane in T.Parallel(block):
                col = tile * block + lane
                if col < n:
                    D[row, col] = T.Cast("float16", T.Cast("float32", C[row, col]) + T.Cast("float32", Bias[col]))

    @T.prim_func
    def activate(D: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, T.ceildiv(n, block), threads=threads) as (row, tile):
            for lane in T.Parallel(block):
                col = tile * block + lane
                if col < n:
                    value = T.Cast("float32", D[row, col])
                    Y[row, col] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    target = {"kind": "hcu", "mcpu": architecture}
    if strategy not in ("separate", "partial", "full"):
        raise ValueError("unsupported matmul epilogue strategy")
    gemm = tilelang.compile(main, target=target)
    if strategy == "full":
        return gemm
    silu = tilelang.compile(activate, target=target)
    bias_add = tilelang.compile(add_bias, target=target) if strategy == "separate" else None

    def call(a, b, bias, output):
        first = torch.empty_like(output)
        gemm(a, b, bias, first)
        if bias_add is not None:
            second = torch.empty_like(output)
            bias_add(first, bias, second)
            silu(second, output)
        else:
            silu(first, output)

    stages = (gemm, bias_add, silu) if bias_add is not None else (gemm, silu)
    call.get_kernel_source = lambda: "\\n".join(stage.get_kernel_source() for stage in stages)
    return call
