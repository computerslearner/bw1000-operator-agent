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
            threads = T.get_thread_binding()
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n,block)):
                for lane in T.Parallel(block):
                    column = tile*block+lane
                    if column < n:
                        partial[lane] += X[row,column]
            T.reduce_sum(partial,total,dim=0)
            if threads == 0:
                for column in T.serial(n - (n//block)*block):
                    total[0] += X[row,(n//block)*block+column]
            Y[row,0] = total[0]

    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main,target={"kind":"hcu","mcpu":arch})
