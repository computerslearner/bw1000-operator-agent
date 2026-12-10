"""HCU FP32 row-sum baseline: one block per row and a serial column-tile loop."""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m,n,block,threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    @T.prim_func
    def main(X: T.Tensor((m,n), "float32"), Y: T.Tensor((m,1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((2*block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n,2*block)):
                for lane in T.Parallel(2*block):
                    column = tile*(2*block)+lane
                    if column < n:
                        partial[lane] += X[row,column]
            T.reduce_sum(partial,total,dim=0)
            Y[row,0] = total[0]

    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main,target={"kind":"hcu","mcpu":arch})
