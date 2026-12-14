"""Auto-composed BW1000 FP32 ReduceSum kernel (per-regime structural dispatch).

Low-row regime (m < 80): strategy=two_stage_split, threads=1024, unroll=1, split_k=16
High-row regime (m >= 80): strategy=two_stage_split, threads=1024, unroll=1, split_k=16
"""
import torch
import tilelang
import tilelang.language as T


def _build_low_m(m, n, arch):
    splits = 16
    chunk_len = (n + splits - 1) // splits
    step_iters = (chunk_len + 1024 - 1) // 1024

    @T.prim_func
    def reduce_part(X: T.Tensor((m, n), "float32"), P: T.Tensor((m, splits), "float32")):
        with T.Kernel(splits, m, threads=1024) as (sp, row):
            partial = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            seg_start = sp * chunk_len
            seg_end = T.min(seg_start + chunk_len, n)
            for lane in T.Parallel(1024):
                acc = T.Cast("float32", 0.0)
                for step in T.serial(step_iters):
                    col = seg_start + step * 1024 + lane
                    if col < seg_end:
                        acc = acc + X[row, col]
                partial[lane] = acc
            T.reduce_sum(partial, total, dim=0)
            P[row, sp] = total[0]

    @T.prim_func
    def reduce_merge(P: T.Tensor((m, splits), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=64) as row:
            partial = T.alloc_fragment((64,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(64):
                if lane < splits:
                    partial[lane] = P[row, lane]
                else:
                    partial[lane] = T.Cast("float32", 0.0)
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    fn_part = tilelang.compile(reduce_part, target={"kind": "hcu", "mcpu": arch})
    fn_merge = tilelang.compile(reduce_merge, target={"kind": "hcu", "mcpu": arch})

    def run_split(X, Y):
        part_buf = torch.empty((m, splits), device=X.device, dtype=torch.float32)
        fn_part(X, part_buf)
        fn_merge(part_buf, Y)

    run_split.get_kernel_source = lambda: fn_part.get_kernel_source() + "\n// --- MERGE ---\n" + fn_merge.get_kernel_source()
    return run_split


def _build_high_m(m, n, arch):
    splits = 16
    chunk_len = (n + splits - 1) // splits
    step_iters = (chunk_len + 1024 - 1) // 1024

    @T.prim_func
    def reduce_part(X: T.Tensor((m, n), "float32"), P: T.Tensor((m, splits), "float32")):
        with T.Kernel(splits, m, threads=1024) as (sp, row):
            partial = T.alloc_fragment((1024,), "float32")
            total = T.alloc_fragment((1,), "float32")
            seg_start = sp * chunk_len
            seg_end = T.min(seg_start + chunk_len, n)
            for lane in T.Parallel(1024):
                acc = T.Cast("float32", 0.0)
                for step in T.serial(step_iters):
                    col = seg_start + step * 1024 + lane
                    if col < seg_end:
                        acc = acc + X[row, col]
                partial[lane] = acc
            T.reduce_sum(partial, total, dim=0)
            P[row, sp] = total[0]

    @T.prim_func
    def reduce_merge(P: T.Tensor((m, splits), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=64) as row:
            partial = T.alloc_fragment((64,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(64):
                if lane < splits:
                    partial[lane] = P[row, lane]
                else:
                    partial[lane] = T.Cast("float32", 0.0)
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    fn_part = tilelang.compile(reduce_part, target={"kind": "hcu", "mcpu": arch})
    fn_merge = tilelang.compile(reduce_merge, target={"kind": "hcu", "mcpu": arch})

    def run_split(X, Y):
        part_buf = torch.empty((m, splits), device=X.device, dtype=torch.float32)
        fn_part(X, part_buf)
        fn_merge(part_buf, Y)

    run_split.get_kernel_source = lambda: fn_part.get_kernel_source() + "\n// --- MERGE ---\n" + fn_merge.get_kernel_source()
    return run_split


def build(m, n, *, block=256, threads=128):
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if m < 80:
        return _build_low_m(m, n, arch)
    return _build_high_m(m, n, arch)
