"""FP32 row-sum with a geometry-gated two-stage column split (one fused callable).

Underfilled geometries (few rows, very long columns: rows <= SPLIT_MAX_ROWS and
cols >= SPLIT_MIN_COLS, with at least MIN_TILES_PER_SEG tiles per segment) map
each row to `split` blocks: stage 1 writes one partial sum per (row, segment)
into a build-time-cached workspace, stage 2 merges the partials in a single wave.
Every other geometry (short rows, or row counts that already fill the 80 CUs)
keeps the parent's exact single-kernel one-block-per-row path, so no extra launch
or workspace is paid where the device is already saturated.

Segment s owns columns [s*tiles_per_seg*block, (s+1)*tiles_per_seg*block), which
partitions [0, n) exactly once; the scalar `column < n` guard absorbs the
overshoot for non-divisible row lengths.

Both stages use the parent's compile-safe idiom: a 1-D fragment accumulator whose
subscript carries its parallel index, an explicit scalar tail guard, and exactly
ONE T.reduce_sum (one tl::AllReduce) per kernel.
"""
import torch
import tilelang
import tilelang.language as T

SPLIT_MAX_ROWS = 16
SPLIT_MIN_COLS = 8192
SPLIT_TARGET_SEGMENTS = 16
SPLIT_THREADS = 256
MIN_TILES_PER_SEG = 4


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    target = {"kind": "hcu", "mcpu": arch}

    parent_cols = threads
    parent_tiles = T.ceildiv(n, parent_cols)

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(parent_tiles):
                for lane in T.Parallel(block):
                    column = tile * block + lane
                    if column < n:
                        partial[lane] += X[row, column]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    split = 1
    if m <= SPLIT_MAX_ROWS and n >= SPLIT_MIN_COLS:
        split = min(SPLIT_TARGET_SEGMENTS, max(1, n // (MIN_TILES_PER_SEG * SPLIT_THREADS)))
    if split < 2:
        return tilelang.compile(main, target=target)

    tiles_per_seg = T.ceildiv(n, split * SPLIT_THREADS)
    seg_stride = tiles_per_seg * SPLIT_THREADS

    @T.prim_func
    def stage1(X: T.Tensor((m, n), "float32"),
               P: T.Tensor((m, split), "float32")):
        with T.Kernel(m * split, threads=SPLIT_THREADS) as bid:
            row = bid // split
            seg = bid % split
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(tiles_per_seg):
                for lane in T.Parallel(block):
                    column = seg * seg_stride + tile * block + lane
                    if column < n:
                        partial[lane] += X[row, column]
            T.reduce_sum(partial, total, dim=0)
            P[row, seg] = total[0]

    @T.prim_func
    def stage2(P: T.Tensor((m, split), "float32"),
               Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=64) as row:
            partial = T.alloc_fragment((64,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for lane in T.Parallel(64):
                if lane < split:
                    partial[lane] = P[row, lane]
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    k1 = tilelang.compile(stage1, target=target)
    k2 = tilelang.compile(stage2, target=target)
    workspace = torch.empty((m, split), dtype=torch.float32, device="cuda")

    class SplitRowSum:
        """Two-launch row sum over a build-time-cached partial-sum workspace."""

        def __init__(self, kernel_stage1, kernel_stage2, scratch):
            self.stage1 = kernel_stage1
            self.stage2 = kernel_stage2
            self.scratch = scratch

        def __call__(self, X, Y):
            self.stage1(X, self.scratch)
            self.stage2(self.scratch, Y)

    return SplitRowSum(k1, k2, workspace)
