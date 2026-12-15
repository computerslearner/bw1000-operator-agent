"""Auto-composed BW1000 FP32 ReduceSum kernel (per-regime structural dispatch).

Low-row regime (m < 80): strategy=reg_unroll, threads=256, unroll=8, split_k=1
High-row regime (m >= 80): strategy=reg_unroll, threads=256, unroll=8, split_k=1
"""
import torch
import tilelang
import tilelang.language as T


def _build_low_m(m, n, arch):
    full_chunks = n // 2048
    tail_start = full_chunks * 2048
    tail_iters = (n - tail_start + 256 - 1) // 256

    @T.prim_func
    def reduce_reg_unroll(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=256) as row:
            acc0 = T.alloc_fragment((256,), "float32")
            acc1 = T.alloc_fragment((256,), "float32")
            acc2 = T.alloc_fragment((256,), "float32")
            acc3 = T.alloc_fragment((256,), "float32")
            acc4 = T.alloc_fragment((256,), "float32")
            acc5 = T.alloc_fragment((256,), "float32")
            acc6 = T.alloc_fragment((256,), "float32")
            acc7 = T.alloc_fragment((256,), "float32")
            partial = T.alloc_fragment((256,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(256):
                acc0[lane] = T.Cast("float32", 0.0)
                acc1[lane] = T.Cast("float32", 0.0)
                acc2[lane] = T.Cast("float32", 0.0)
                acc3[lane] = T.Cast("float32", 0.0)
                acc4[lane] = T.Cast("float32", 0.0)
                acc5[lane] = T.Cast("float32", 0.0)
                acc6[lane] = T.Cast("float32", 0.0)
                acc7[lane] = T.Cast("float32", 0.0)
                for c in T.serial(full_chunks):
                    base = c * 2048
                    acc0[lane] = acc0[lane] + X[row, base + 0 + lane]
                    acc1[lane] = acc1[lane] + X[row, base + 256 + lane]
                    acc2[lane] = acc2[lane] + X[row, base + 512 + lane]
                    acc3[lane] = acc3[lane] + X[row, base + 768 + lane]
                    acc4[lane] = acc4[lane] + X[row, base + 1024 + lane]
                    acc5[lane] = acc5[lane] + X[row, base + 1280 + lane]
                    acc6[lane] = acc6[lane] + X[row, base + 1536 + lane]
                    acc7[lane] = acc7[lane] + X[row, base + 1792 + lane]
                partial[lane] = acc0[lane] + acc1[lane] + acc2[lane] + acc3[lane] + acc4[lane] + acc5[lane] + acc6[lane] + acc7[lane]
                for t in T.serial(tail_iters):
                    col = tail_start + t * 256 + lane
                    if col < n:
                        partial[lane] = partial[lane] + X[row, col]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    return tilelang.compile(reduce_reg_unroll, target={"kind": "hcu", "mcpu": arch})


def _build_high_m(m, n, arch):
    full_chunks = n // 2048
    tail_start = full_chunks * 2048
    tail_iters = (n - tail_start + 256 - 1) // 256

    @T.prim_func
    def reduce_reg_unroll(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=256) as row:
            acc0 = T.alloc_fragment((256,), "float32")
            acc1 = T.alloc_fragment((256,), "float32")
            acc2 = T.alloc_fragment((256,), "float32")
            acc3 = T.alloc_fragment((256,), "float32")
            acc4 = T.alloc_fragment((256,), "float32")
            acc5 = T.alloc_fragment((256,), "float32")
            acc6 = T.alloc_fragment((256,), "float32")
            acc7 = T.alloc_fragment((256,), "float32")
            partial = T.alloc_fragment((256,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(256):
                acc0[lane] = T.Cast("float32", 0.0)
                acc1[lane] = T.Cast("float32", 0.0)
                acc2[lane] = T.Cast("float32", 0.0)
                acc3[lane] = T.Cast("float32", 0.0)
                acc4[lane] = T.Cast("float32", 0.0)
                acc5[lane] = T.Cast("float32", 0.0)
                acc6[lane] = T.Cast("float32", 0.0)
                acc7[lane] = T.Cast("float32", 0.0)
                for c in T.serial(full_chunks):
                    base = c * 2048
                    acc0[lane] = acc0[lane] + X[row, base + 0 + lane]
                    acc1[lane] = acc1[lane] + X[row, base + 256 + lane]
                    acc2[lane] = acc2[lane] + X[row, base + 512 + lane]
                    acc3[lane] = acc3[lane] + X[row, base + 768 + lane]
                    acc4[lane] = acc4[lane] + X[row, base + 1024 + lane]
                    acc5[lane] = acc5[lane] + X[row, base + 1280 + lane]
                    acc6[lane] = acc6[lane] + X[row, base + 1536 + lane]
                    acc7[lane] = acc7[lane] + X[row, base + 1792 + lane]
                partial[lane] = acc0[lane] + acc1[lane] + acc2[lane] + acc3[lane] + acc4[lane] + acc5[lane] + acc6[lane] + acc7[lane]
                for t in T.serial(tail_iters):
                    col = tail_start + t * 256 + lane
                    if col < n:
                        partial[lane] = partial[lane] + X[row, col]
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
