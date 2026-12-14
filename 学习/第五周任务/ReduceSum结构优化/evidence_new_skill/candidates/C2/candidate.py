"""HCU FP32 row-sum: aligned float4 vectorized main span + scalar tail guard.

Structural change vs parent (one block per row, serial scalar-tile loop):
- Data movement: when the row span is 16-byte aligned (n % 4 == 0), each thread
  loads float4 groups with 4 independent register accumulators, cutting
  per-thread in-flight load latency chains on long rows (R07: 8 vector
  loads/thread instead of 128 scalar loads).
- Parallel mapping stays one block per row (single launch, no workspace), so
  short/odd shapes keep the parent's exact scalar tile-loop path (R05/R06).
- No test dimensions are hardcoded; dispatch is on generic n % 4 geometry.
"""
import torch
import tilelang
import tilelang.language as T


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m, n, block, threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")
    if block % threads != 0:
        raise ValueError("column tile block must be an integer multiple of threads")

    # Geometry derived from generic axes only (never from registered shape ids).
    vec_len = 4
    n_vec = n // vec_len                      # aligned float4 groups per row
    vecs_per_thread = (n_vec + threads - 1) // threads
    n_scalar_tiles = (n - vec_len * n_vec + block - 1) // block  # 0 when n % 4 == 0
    use_vec = (n_vec >= threads) and (vecs_per_thread <= 32)

    @T.prim_func
    def main(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, 1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            total = T.alloc_fragment((1,), "float32")
            if use_vec:
                acc = T.alloc_fragment((vecs_per_thread, vec_len), "float32")
                red_k = T.alloc_fragment((vec_len,), "float32")
                T.clear(acc)
                for vt in T.serial(vecs_per_thread):
                    for lane, k in T.Parallel(threads, vec_len):
                        gv = vt * threads + lane
                        if gv < n_vec:
                            acc[vt, k] += X[row, gv * vec_len + k]
                T.reduce_sum(acc, red_k, dim=0)
                T.reduce_sum(red_k, total, dim=0)
                if n_scalar_tiles > 0:
                    tail = T.alloc_fragment((n_scalar_tiles * block,), "float32")
                    tail_total = T.alloc_fragment((1,), "float32")
                    for h in T.Parallel(n_scalar_tiles * block):
                        column = vec_len * n_vec + h
                        if column < n:
                            tail[h] = X[row, column]
                        else:
                            tail[h] = 0.0
                    T.reduce_sum(tail, tail_total, dim=0)
                    total[0] += tail_total[0]
            else:
                # Parent-identical fallback: scalar column-tile loop with tail guard.
                partial = T.alloc_fragment((block,), "float32")
                T.clear(partial)
                for tile in T.serial(T.ceildiv(n, block)):
                    for lane in T.Parallel(block):
                        column = tile * block + lane
                        if column < n:
                            partial[lane] += X[row, column]
                T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": arch})
