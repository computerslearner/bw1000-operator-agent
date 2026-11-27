import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    width = max(threads, 1 << (n - 1).bit_length())

    @T.prim_func
    def main(X: T.Tensor((m, n), "float16"), G: T.Tensor((n,), "float16"),
             Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, threads=threads) as row:
            values = T.alloc_fragment((width,), "float32")
            squared = T.alloc_fragment((width,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(width):
                values[i] = T.if_then_else(i < n, T.Cast("float32", X[row, i]), T.float32(0))
                squared[i] = values[i] * values[i]
            T.reduce_sum(squared, total, dim=0)
            for i in T.Parallel(width):
                if i < n:
                    Y[row, i] = T.Cast("float16", values[i] * T.rsqrt(total[0] / n + T.float32(1e-5))
                                       * T.Cast("float32", G[i]))

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": architecture})
