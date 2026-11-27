"""FP16 Add+ReLU with explicit addition rounding."""
import torch
import tilelang
import tilelang.language as T


def build(n, *, block=256, threads=128):
    if any(type(v) is not int or v <= 0 for v in (n, block, threads)):
        raise ValueError("n, block, threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    @T.prim_func
    def main(A: T.Tensor((n,), "float16"),
             B: T.Tensor((n,), "float16"),
             C: T.Tensor((n,), "float16")):
        with T.Kernel(T.ceildiv(n, block), threads=threads) as bx:
            for i in T.Parallel(block):
                j = bx * block + i
                if j < n:
                    summed = T.Cast("float16", T.Cast("float32", A[j]) + T.Cast("float32", B[j]))
                    C[j] = T.Cast("float16", T.max(T.Cast("float32", summed), T.float32(0)))

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
