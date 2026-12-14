"""Auto-composed BW1000 FP32 ReduceSum kernel (per-regime structural dispatch).

Low-row regime (m < 80): strategy=reg_unroll, threads=1024, unroll=4, split_k=1
High-row regime (m >= 80): strategy=reg_unroll, threads=1024, unroll=4, split_k=1
"""
import torch
import tilelang
import tilelang.language as T


def _build_low_m(m, n, arch):
    full_chunks = n // 4096
    tail_start = full_chunks * 4096
    tail_iters = (n - tail_start + 1024 - 1) // 1024

    @T.prim_func
    def reduce_reg_unroll(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=1024) as row:
            acc0 = T.alloc_fragment((1024,), "float32")
            acc1 = T.alloc_fragment((1024,), "float32")
            acc2 = T.alloc_fragment((1024,), "float32")
            acc3 = T.alloc_fragment((1024,), "float32")
            partial = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(1024):
                acc0[lane] = T.Cast("float32", 0.0)
                acc1[lane] = T.Cast("float32", 0.0)
                acc2[lane] = T.Cast("float32", 0.0)
                acc3[lane] = T.Cast("float32", 0.0)
                for c in T.serial(full_chunks):
                    base = c * 4096
                    acc0[lane] = acc0[lane] + X[row, base + 0 + lane]
                    acc1[lane] = acc1[lane] + X[row, base + 1024 + lane]
                    acc2[lane] = acc2[lane] + X[row, base + 2048 + lane]
                    acc3[lane] = acc3[lane] + X[row, base + 3072 + lane]
                val = acc0[lane] + acc1[lane] + acc2[lane] + acc3[lane]
                for t in T.serial(tail_iters):
                    col = tail_start + t * 1024 + lane
                    if col < n:
                        val = val + X[row, col]
                partial[lane] = val
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(reduce_reg_unroll, target={"kind": "hcu", "mcpu": arch})


def _build_high_m(m, n, arch):
    full_chunks = n // 4096
    tail_start = full_chunks * 4096
    tail_iters = (n - tail_start + 1024 - 1) // 1024

    @T.prim_func
    def reduce_reg_unroll(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=1024) as row:
            acc0 = T.alloc_fragment((1024,), "float32")
            acc1 = T.alloc_fragment((1024,), "float32")
            acc2 = T.alloc_fragment((1024,), "float32")
            acc3 = T.alloc_fragment((1024,), "float32")
            partial = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(1024):
                acc0[lane] = T.Cast("float32", 0.0)
                acc1[lane] = T.Cast("float32", 0.0)
                acc2[lane] = T.Cast("float32", 0.0)
                acc3[lane] = T.Cast("float32", 0.0)
                for c in T.serial(full_chunks):
                    base = c * 4096
                    acc0[lane] = acc0[lane] + X[row, base + 0 + lane]
                    acc1[lane] = acc1[lane] + X[row, base + 1024 + lane]
                    acc2[lane] = acc2[lane] + X[row, base + 2048 + lane]
                    acc3[lane] = acc3[lane] + X[row, base + 3072 + lane]
                val = acc0[lane] + acc1[lane] + acc2[lane] + acc3[lane]
                for t in T.serial(tail_iters):
                    col = tail_start + t * 1024 + lane
                    if col < n:
                        val = val + X[row, col]
                partial[lane] = val
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(reduce_reg_unroll, target={"kind": "hcu", "mcpu": arch})


def build(m, n, *, block=256, threads=128):
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if m < 80:
        return _build_low_m(m, n, arch)
    return _build_high_m(m, n, arch)
