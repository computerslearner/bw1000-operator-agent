import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    width = max(threads, 1 << (n - 1).bit_length())

    @T.prim_func
    def main(X: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, threads=threads) as row:
            values = T.alloc_fragment((width,), "float32")
            exponentials = T.alloc_fragment((width,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            denominator = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(width):
                values[i] = T.if_then_else(i < n, T.Cast("float32", X[row, i]), T.float32(-1e30))
            T.reduce_max(values, maximum, dim=0)
            for i in T.Parallel(width):
                exponentials[i] = T.if_then_else(i < n, T.exp(values[i] - maximum[0]), T.float32(0))
            T.reduce_sum(exponentials, denominator, dim=0)
            for i in T.Parallel(width):
                if i < n:
                    Y[row, i] = T.Cast("float16", exponentials[i] / denominator[0])

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": architecture})
