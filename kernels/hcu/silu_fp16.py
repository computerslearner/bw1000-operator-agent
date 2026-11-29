"""Tail-safe SiLU kernel for extension integration."""
import torch
import tilelang
import tilelang.language as T


def build(n, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (n, block, threads)) or threads > 1024:
        raise ValueError("invalid SiLU build dimensions")

    @T.prim_func
    def main(X: T.Tensor((n,), "float16"), Y: T.Tensor((n,), "float16")):
        with T.Kernel(T.ceildiv(n, block), threads=threads) as bx:
            for i in T.Parallel(block):
                index = bx * block + i
                if index < n:
                    value = T.Cast("float32", X[index])
                    Y[index] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind":"hcu", "mcpu":arch})
