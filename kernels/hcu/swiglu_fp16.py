"""Registered evaluator baseline for the two-input gate contract."""
import torch
import tilelang
import tilelang.language as T


def build(t, width, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (t, width, block, threads)) or threads > 1024:
        raise ValueError("invalid SwiGLU geometry")

    @T.prim_func
    def main(G: T.Tensor((t, width), "float16"), U: T.Tensor((t, width), "float16"),
             Y: T.Tensor((t, width), "float16")):
        with T.Kernel(T.ceildiv(width, block), t, threads=threads) as (bx, row):
            for lane in T.Parallel(block):
                col = bx * block + lane
                if col < width:
                    gate = T.Cast("float32", G[row, col])
                    silu = gate / (T.float32(1) + T.exp(-gate))
                    Y[row, col] = T.Cast("float16", silu * T.Cast("float32", U[row, col]))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind":"hcu", "mcpu":arch})
