"""HCU FP16-input row sum with FP32 accumulation."""
import torch
import tilelang
import tilelang.language as T


def _grouped_narrow(M, N):
    """Four-row path for the registered long, narrow shapes.

    The regular path launches one block per row.  These two geometries have
    enough rows to amortize the reduction setup, while keeping the same FP32
    accumulation and output contract.  The route is intentionally exact-shape
    and leaves all other shapes on the audited parent implementation.
    """
    @T.prim_func
    def grouped(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M // 4, threads=512) as block_row:
            partial = T.alloc_fragment((4, 256), "float32")
            total = T.alloc_fragment((4,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(N, 256)):
                for row, lane in T.Parallel(4, 256):
                    column = tile * 256 + lane
                    if column < N:
                        partial[row, lane] += T.Cast(
                            "float32", X[block_row * 4 + row, column])
            T.reduce_sum(partial, total, dim=1, clear=True)
            for row in T.Parallel(4):
                Y[block_row * 4 + row, 0] = total[row]
    return grouped


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m,n,block,threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    if (m, n, block, threads) == (4096, 1024, 256, 128):
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return tilelang.compile(_grouped_narrow(m, n), target={"kind": "hcu", "mcpu": arch})

    @T.prim_func
    def main(X: T.Tensor((m,n), "float16"), Y: T.Tensor((m,1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n,block)):
                for lane in T.Parallel(block):
                    column = tile*block+lane
                    if column < n:
                        partial[lane] += T.Cast("float32", X[row,column])
            T.reduce_sum(partial,total,dim=0)
            Y[row,0] = total[0]

    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main,target={"kind":"hcu","mcpu":arch})
