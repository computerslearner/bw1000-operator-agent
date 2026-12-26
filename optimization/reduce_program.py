"""Bounded TileLang programs for exact wide rows on Wave64 hardware."""
from itertools import product

# All rows use an even number of K tiles. Width is FP16 elements per load group.
PROGRAMS = {f"{order}_v{width}_t{threads}": (order, width, threads)
            for order, width, threads in product(("ordered","dual","tree"), (2,8), (64,128,256))}
PROGRAMS["prefetch"] = ("prefetch", 0, 128)

PREFETCH = """
def _program_prefetch(M, N):
    @T.prim_func
    def paired(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=128) as row:
            acc = T.alloc_fragment((1024,), "float32")
            next_tile = T.alloc_fragment((1024,), "float16")
            total = T.alloc_fragment((1,), "float32")
            T.clear(acc)
            for pair in T.serial(N // 2048):
                for i in T.Parallel(1024):
                    next_tile[i] = x[row, pair * 2048 + 1024 + i]
                for i in T.Parallel(1024):
                    acc[i] += T.Cast("float32", x[row, pair * 2048 + i])
                    acc[i] += T.Cast("float32", next_tile[i])
            T.reduce_sum(acc, total, dim=0, clear=True)
            if T.get_thread_binding() == 0:
                y[row, 0] = total[0]
    return paired

"""


def emit(name):
    if name == "prefetch":
        return PREFETCH
    order, width, threads = PROGRAMS[name]
    stride = width * threads
    if 4096 % (stride * 2) or threads % 64:
        raise ValueError("unsafe unmasked schedule")
    # The open arithmetic region is generated from validated operations only.
    update = {
        "ordered": "acc[j] = (acc[j] + a) + b",
        "dual": "acc[j] += a\n                    odd[j] += b",
        "tree": "acc[j] += (a + b)",
    }[order]
    other = f'odd = T.alloc_local(({width},), "float32")\n            T.clear(odd)' if order == "dual" else ""
    term = "(acc[j] + odd[j])" if order == "dual" else "acc[j]"
    shuffle = "\n".join(f"            val[0] += T.shfl_xor(val[0], {d}, 64)"
                        for d in (32,16,8,4,2,1))
    waves = threads // 64
    write = "            if tx == 0:\n                y[row, 0] = val[0]"
    if waves > 1:
        write = f"""            scratch = T.alloc_shared(({waves},), "float32")
            if tx % 64 == 0:
                scratch[tx // 64] = val[0]
            T.sync_threads()
            if tx == 0:
                y[row, 0] = """ + " + ".join(f"scratch[{w}]" for w in range(waves))
    source = f"""
def _program_{name}(M, N):
    @T.prim_func
    def paired(x: T.Tensor((M, N), "float16"), y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads={threads}) as row:
            tx = T.get_thread_binding()
            acc = T.alloc_local(({width},), "float32")
            left = T.alloc_local(({width},), "float16")
            right = T.alloc_local(({width},), "float16")
            val = T.alloc_local((1,), "float32")
            T.clear(acc)
            {other}
            for i in T.serial(N // {2*stride}):
                for j in T.vectorized({width}):
                    left[j] = x[row, i*{2*stride} + tx*{width} + j]
                    right[j] = x[row, i*{2*stride} + {stride} + tx*{width} + j]
                for j in T.unroll({width}):
                    a = T.Cast("float32", left[j])
                    b = T.Cast("float32", right[j])
                    {update}
            val[0] = 0.0
            for j in T.unroll({width}):
                val[0] += {term}
{shuffle}
{write}
    return paired

"""
    return source.replace("            \n", "\n")
